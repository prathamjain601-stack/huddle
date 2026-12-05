"""Huddle data pipeline.
Reads Cricsheet IPL ball-by-ball JSON (zip), and for each showcase match builds:
  - ball-by-ball replay with win probability (models trained ONLY on matches before that date)
  - leverage / drama score per ball (drives "tune in now" alerts)
  - pre-match stats packs: head-to-heads, venue, death overs, records (drive fact cards)
Usage: python build.py <ipl_json.zip> <out.json>
"""
import json, sys, zipfile, math
from collections import defaultdict
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

SHOWCASE = [
    dict(file='1359487.json', title='The Rinku Singh match', short={'Gujarat Titans':'GT','Kolkata Knight Riders':'KKR'}),
    dict(file='1473511.json', title='IPL 2025 Final', short={'Royal Challengers Bengaluru':'RCB','Punjab Kings':'PBKS'}),
    dict(file='1527687.json', title='One-run thriller in Delhi', short={'Gujarat Titans':'GT','Delhi Capitals':'DC'}),
]
NAMES = {
 'J Little':'Josh Little','WP Saha':'Wriddhiman Saha','Shubman Gill':'Shubman Gill','B Sai Sudharsan':'Sai Sudharsan','A Manohar':'Abhinav Manohar',
 'V Shankar':'Vijay Shankar','DA Miller':'David Miller','R Tewatia':'Rahul Tewatia','Rashid Khan':'Rashid Khan','AS Joseph':'Alzarri Joseph',
 'Mohammed Shami':'Mohammed Shami','Yash Dayal':'Yash Dayal','Suyash Sharma':'Suyash Sharma','Rahmanullah Gurbaz':'Rahmanullah Gurbaz',
 'N Jagadeesan':'N Jagadeesan','VR Iyer':'Venkatesh Iyer','N Rana':'Nitish Rana','RK Singh':'Rinku Singh','AD Russell':'Andre Russell',
 'SP Narine':'Sunil Narine','SN Thakur':'Shardul Thakur','UT Yadav':'Umesh Yadav','LH Ferguson':'Lockie Ferguson','CV Varun':'Varun Chakravarthy',
 'PD Salt':'Phil Salt','V Kohli':'Virat Kohli','MA Agarwal':'Mayank Agarwal','RM Patidar':'Rajat Patidar','LS Livingstone':'Liam Livingstone',
 'JM Sharma':'Jitesh Sharma','R Shepherd':'Romario Shepherd','KH Pandya':'Krunal Pandya','B Kumar':'Bhuvneshwar Kumar','JR Hazlewood':'Josh Hazlewood',
 'YS Chahal':'Yuzvendra Chahal','Priyansh Arya':'Priyansh Arya','P Simran Singh':'Prabhsimran Singh','JP Inglis':'Josh Inglis','SS Iyer':'Shreyas Iyer',
 'N Wadhera':'Nehal Wadhera','Shashank Singh':'Shashank Singh','MP Stoinis':'Marcus Stoinis','Azmatullah Omarzai':'Azmatullah Omarzai',
 'KA Jamieson':'Kyle Jamieson','Vijaykumar Vyshak':'Vijaykumar Vyshak','Arshdeep Singh':'Arshdeep Singh',
 'M Shahrukh Khan':'Shahrukh Khan','JC Buttler':'Jos Buttler','Washington Sundar':'Washington Sundar','GD Phillips':'Glenn Phillips',
 'K Rabada':'Kagiso Rabada','Mohammed Siraj':'Mohammed Siraj','Ashok Sharma':'Ashok Sharma','M Prasidh Krishna':'Prasidh Krishna',
 'Mukesh Kumar':'Mukesh Kumar','P Nissanka':'Pathum Nissanka','KL Rahul':'KL Rahul','Sameer Rizvi':'Sameer Rizvi','AR Patel':'Axar Patel',
 'T Stubbs':'Tristan Stubbs','V Nigam':'Vipraj Nigam','Kuldeep Yadav':'Kuldeep Yadav','L Ngidi':'Lungi Ngidi','T Natarajan':'T Natarajan',
}
RECORD_NAMES = {'CH Gayle':'Chris Gayle','P Parameswaran':'Prasanth Parameswaran','YS Chahal':'Yuzvendra Chahal','YBK Jaiswal':'Yashasvi Jaiswal',
                'KL Rahul':'KL Rahul','PJ Cummins':'Pat Cummins','HV Patel':'Harshal Patel'}
TEAM_ALIAS = {'Royal Challengers Bangalore':'Royal Challengers Bengaluru','Kings XI Punjab':'Punjab Kings','Delhi Daredevils':'Delhi Capitals',
              'Rising Pune Supergiants':'Rising Pune Supergiant'}
BOWLER_KINDS = {'bowled','caught','lbw','stumped','caught and bowled','hit wicket'}
def team(t): return TEAM_ALIAS.get(t, t)
def vkey(v):
    l = v.lower()
    for k, keys in {'ahmedabad':['narendra modi','sardar patel','motera'],'delhi':['arun jaitley','feroz shah kotla'],
                    'bengaluru':['chinnaswamy'],'kolkata':['eden gardens'],'mumbai-w':['wankhede'],'chennai':['chidambaram','chepauk']}.items():
        if any(x in l for x in keys): return k
    return l.split(',')[0].strip()
VENUE_NAME = {'ahmedabad':'Narendra Modi Stadium, Ahmedabad','delhi':'Arun Jaitley Stadium, Delhi'}
def legal(b):
    e = b.get('extras', {}); return 'wides' not in e and 'noballs' not in e
def faced(b): return 'wides' not in b.get('extras', {})
def bowler_runs(b):
    e = b.get('extras', {}); return b['runs']['total'] - e.get('byes', 0) - e.get('legbyes', 0)

def load(zpath):
    z = zipfile.ZipFile(zpath); ms = []
    for n in z.namelist():
        if not n.endswith('.json'): continue
        d = json.loads(z.read(n)); d['_file'] = n; d['_date'] = d['info']['dates'][0]; d['_year'] = int(d['_date'][:4]); ms.append(d)
    ms.sort(key=lambda d: d['_date']); return ms

def clean(d):
    """Complete 20-over matches with a result decided normally."""
    i = d['info']; o = i.get('outcome', {})
    if len(d['innings']) < 2 or 'method' in o or 'winner' not in o or i.get('overs') != 20: return False
    t = d['innings'][1].get('target', {})
    return t.get('overs') == 20 and not d['innings'][1].get('super_over') and not d['innings'][0].get('super_over')

def states(inn):
    """Yield per delivery: (delivery, over, score, wkts, legal_balls) AFTER the delivery."""
    s = w = lb = 0
    for ov in inn['overs']:
        for b in ov['deliveries']:
            s += b['runs']['total']; w += len(b.get('wickets', []))
            if legal(b): lb += 1
            yield b, ov['over'], s, w, lb

# ---------------- win probability models ----------------
# Smooth logistic models on engineered features (beat gradient-boosted trees on held-out log-loss and
# don't jitter ball to ball). Recent seasons are up-weighted because scoring levels shift by era.
def F1(X):
    s, w, bl, yr = X.T; f = bl / 120; crr = s * 6 / (120 - bl + 12); e = (yr - 2015) / 5
    return np.c_[s / 100, w, w * f, w ** 2 * f / 10, crr * f, f, s / 100 * e, e, e * f, crr]
def F2(X):
    need, bl, wl, yr = X.T; lb = np.log1p(bl); r = np.minimum(need * 6 / np.maximum(bl, 1), 36); e = (yr - 2015) / 5
    return np.c_[r, r ** 2 / 10, lb, wl, wl ** 2 / 10, r * lb, wl * lb, r * wl, np.log1p(need), e, e * r]
def train(history):
    X1, y1, w1s, X2, y2, w2s = [], [], [], [], [], []
    last = max(d['_year'] for d in history)
    for d in history:
        if not clean(d): continue
        yr = d['_year']; wt = 3.0 if yr >= last - 1 else 1.0
        win1 = team(d['info']['outcome']['winner']) == team(d['innings'][0]['team'])
        X1.append([0, 0, 120, yr]); y1.append(win1); w1s.append(wt)
        for b, ov, s, w, lb in states(d['innings'][0]):
            X1.append([s, w, 120 - lb, yr]); y1.append(win1); w1s.append(wt)
        tgt = d['innings'][1]['target']['runs']
        X2.append([tgt, 120, 10, yr]); y2.append(not win1); w2s.append(wt)
        for b, ov, s, w, lb in states(d['innings'][1]):
            need, bl, wl = tgt - s, 120 - lb, 10 - w
            if need <= 0 or wl <= 0 or bl <= 0: continue
            X2.append([need, bl, wl, yr]); y2.append(not win1); w2s.append(wt)
    mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    m1 = mk().fit(F1(np.array(X1, float)), np.array(y1), logisticregression__sample_weight=np.array(w1s))
    m2 = mk().fit(F2(np.array(X2, float)), np.array(y2), logisticregression__sample_weight=np.array(w2s))
    return m1, m2, len(y1), len(y2)

def p_first(m1, s, w, bl, yr):
    if w >= 10: bl = 0
    return float(m1.predict_proba(F1(np.array([[s, w, bl, yr]], float)))[0][1])
def p_chase(m2, need, bl, wl, yr):
    if need <= 0: return 1.0
    if wl <= 0 or bl <= 0: return 0.0
    return float(m2.predict_proba(F2(np.array([[need, bl, wl, yr]], float)))[0][1])

# ---------------- pre-match stats ----------------
def blank_bat(): return dict(inns=0, runs=0, balls=0, outs=0, f4=0, f6=0, fifties=0, hs=0)
def blank_bowl(): return dict(balls=0, runs=0, wkts=0, inns=0, best=[0, 99])

def stats_before(history, players, teamA, teamB, venue_k, year):
    P = set(players)
    bat = defaultdict(lambda: dict(all=blank_bat(), venue=blank_bat(), death=blank_bat(), chase=blank_bat(), season=blank_bat(), opp=blank_bat()))
    bowl = defaultdict(lambda: dict(all=blank_bowl(), venue=blank_bowl(), death=blank_bowl(), season=blank_bowl(), opp=blank_bowl()))
    h2h = defaultdict(lambda: dict(balls=0, runs=0, outs=0, f4=0, f6=0, dots=0))
    rec = dict(over=dict(runs=0), lastover=dict(need=0), hattricks=[], fifty=dict(balls=99), sixes_inn=dict(n=0))
    venue = dict(matches=0, firsts=[], hichase=dict(runs=0))
    era = []  # (first innings score, batting-first won, year) for clean matches since 2018
    th = dict(n=0, w={teamA: 0, teamB: 0}, last=None)
    opp_of = {teamA: teamB, teamB: teamA}
    for d in history:
        i = d['info']; vk = vkey(i['venue']); yr = d['_year']; ok = clean(d)
        teams = [team(t) for t in i['teams']]
        if set(teams) == {teamA, teamB} and 'winner' in i.get('outcome', {}):
            th['n'] += 1; wnr = team(i['outcome']['winner']); th['w'][wnr] += 1
            th['last'] = dict(winner=wnr, year=yr, by=i['outcome']['by'])
        if ok:
            s1 = sum(b['runs']['total'] for o in d['innings'][0]['overs'] for b in o['deliveries'])
            w1 = team(i['outcome']['winner']) == team(d['innings'][0]['team'])
            if yr >= 2018: era.append([s1, int(w1), yr])
            if vk == venue_k:
                venue['matches'] += 1; venue['firsts'].append([s1, int(w1), yr])
                if not w1 and s1 + 1 > venue['hichase']['runs']:
                    venue['hichase'] = dict(runs=s1 + 1, team=team(d['innings'][1]['team']), year=yr)
            # last-over chase record
            tgt = d['innings'][1]['target']['runs']; sc = 0; need19 = None
            for ov in d['innings'][1]['overs']:
                if ov['over'] == 19: need19 = tgt - sc
                sc += sum(b['runs']['total'] for b in ov['deliveries'])
            if need19 and not w1 and need19 > rec['lastover']['need']:
                rec['lastover'] = dict(need=need19, team=team(d['innings'][1]['team']), year=yr)
        for ii, inn in enumerate(d['innings'][:2]):
            bteam = team(inn['team']); fteam = [t for t in teams if t != bteam]; fteam = fteam[0] if fteam else ''
            seen_bat = {}; seen_bowl = {}; cnt6 = defaultdict(int); hat = defaultdict(int)
            for ov in inn['overs']:
                orun = sum(b['runs']['total'] for b in ov['deliveries'])
                if orun > rec['over']['runs']:
                    rec['over'] = dict(runs=orun, bowler=ov['deliveries'][0]['bowler'], batter=ov['deliveries'][0]['batter'], year=yr, team=bteam)
                for b in ov['deliveries']:
                    bt, bw = b['batter'], b['bowler']; rb = b['runs']['batter']; wk = b.get('wickets', [])
                    # hat-tricks (all bowlers)
                    bw_w = any(x['kind'] in BOWLER_KINDS for x in wk)
                    if bw_w:
                        hat[bw] += 1
                        if hat[bw] == 3: rec['hattricks'].append(dict(bowler=bw, year=yr, team=fteam)); hat[bw] = 0
                    elif legal(b) or wk: hat[bw] = 0
                    if faced(b):
                        st = seen_bat.setdefault(bt, dict(r=0, b=0))
                        st['r'] += rb; st['b'] += 1
                        if st['r'] >= 50 and 'f' not in st:
                            st['f'] = st['b']
                            if st['b'] < rec['fifty']['balls']: rec['fifty'] = dict(balls=st['b'], batter=bt, year=yr, team=bteam)
                    if rb == 6:
                        cnt6[bt] += 1
                        if cnt6[bt] > rec['sixes_inn']['n']: rec['sixes_inn'] = dict(n=cnt6[bt], batter=bt, year=yr)
                    keys_bat = ['all'] + (['venue'] if vk == venue_k else []) + (['death'] if ov['over'] >= 15 else []) + \
                               (['chase'] if ii == 1 else []) + (['season'] if yr == year else [])
                    if bt in P:
                        ks = keys_bat[:]
                        if fteam == opp_of.get(player_team.get(bt)): ks.append('opp')
                        for k in set(ks):
                            S = bat[bt][k]
                            if faced(b): S['balls'] += 1
                            S['runs'] += rb; S['f4'] += rb == 4; S['f6'] += rb == 6
                    if bw in P:
                        ks = ['all'] + (['venue'] if vk == venue_k else []) + (['death'] if ov['over'] >= 15 else []) + (['season'] if yr == year else [])
                        if bteam == opp_of.get(player_team.get(bw)): ks.append('opp')
                        for k in ks:
                            S = bowl[bw][k]; S['balls'] += legal(b); S['runs'] += bowler_runs(b); S['wkts'] += bw_w
                        sb = seen_bowl.setdefault(bw, dict(w=0, r=0, ks=ks)); sb['w'] += bw_w; sb['r'] += bowler_runs(b)
                    for x in wk:
                        po = x['player_out']
                        if po in P:
                            ks = ['all'] + (['venue'] if vk == venue_k else []) + (['death'] if ov['over'] >= 15 else []) + (['chase'] if ii == 1 else []) + (['season'] if yr == year else [])
                            if fteam == opp_of.get(player_team.get(po)): ks.append('opp')
                            for k in ks: bat[po][k]['outs'] += 1
                    if bt in P and bw in P and player_team.get(bt) != player_team.get(bw):
                        H = h2h[bt + '|' + bw]
                        if faced(b): H['balls'] += 1
                        H['runs'] += rb; H['f4'] += rb == 4; H['f6'] += rb == 6
                        H['dots'] += (rb == 0 and legal(b))
                        H['outs'] += any(x['player_out'] == bt and x['kind'] in BOWLER_KINDS for x in wk)
            # innings-level aggregates
            for bt, st in seen_bat.items():
                if bt not in P: continue
                ks = ['all'] + (['venue'] if vk == venue_k else []) + (['chase'] if ii == 1 else []) + (['season'] if yr == year else [])
                if fteam == opp_of.get(player_team.get(bt)): ks.append('opp')
                for k in ks:
                    S = bat[bt][k]; S['inns'] += 1; S['hs'] = max(S['hs'], st['r']); S['fifties'] += st['r'] >= 50
            for bw, sb in seen_bowl.items():
                for k in sb['ks']:
                    S = bowl[bw][k]; S['inns'] += 1
                    if (sb['w'], -sb['r']) > (S['best'][0], -S['best'][1]): S['best'] = [sb['w'], sb['r']]
    return dict(bat=bat, bowl=bowl, h2h={k: v for k, v in h2h.items() if v['balls']}, rec=rec, venue=venue, era=era, th=th)

player_team = {}

def chase_hist(history):
    """For each prior clean chase: {balls_left: (need, won)} using the last state at that balls_left."""
    out = []
    for d in history:
        if not clean(d): continue
        won = team(d['info']['outcome']['winner']) == team(d['innings'][1]['team'])
        tgt = d['innings'][1]['target']['runs']; m = {}
        for b, ov, s, w, lb in states(d['innings'][1]):
            if 120 - lb <= 36: m[120 - lb] = tgt - s
        out.append((m, won))
    return out

def nm(d, *keys):
    d = dict(d)
    for k in keys: d[k] = RECORD_NAMES.get(d[k], NAMES.get(d[k], d[k]))
    return d

def build_match(all_ms, spec):
    global player_team
    d = next(m for m in all_ms if m['_file'] == spec['file']); i = d['info']; date = d['_date']; yr = d['_year']
    hist = [m for m in all_ms if m['_date'] < date]
    teams = [team(t) for t in i['teams']]
    A = team(d['innings'][0]['team']); B = [t for t in teams if t != A][0]
    player_team = {p: team(t) for t, ps in i['players'].items() for p in ps}
    m1, m2, n1, n2 = train(hist)
    print(spec['file'], 'trained on', len([h for h in hist if clean(h)]), 'matches', n1, n2, file=sys.stderr)
    # ---- replay ----
    balls = []; tgt = d['innings'][1]['target']['runs']
    for ii, inn in enumerate(d['innings'][:2]):
        bat_runs = defaultdict(int)
        for b, ov, s, w, lb in states(inn):
            bl = 120 - lb; bat_runs[b['batter']] += b['runs']['batter']
            if ii == 0:
                wpA = p_first(m1, s, w, bl, yr)
                if bl == 0 or w >= 10: wpA = 1 - p_chase(m2, tgt, 120, 10, yr)
                six = p_first(m1, s + 6, w, max(bl - 1, 0), yr); wkt = p_first(m1, s, w + 1, max(bl - 1, 0), yr)
                lev = abs(six - wkt)
                if bl == 0 or w >= 10: lev = abs(p_chase(m2, tgt - 6, 119, 10, yr) - p_chase(m2, tgt, 119, 9, yr))
                need = None
            else:
                need = tgt - s; pc = p_chase(m2, need, bl, 10 - w, yr); wpA = 1 - pc
                lev = 0 if (need <= 0 or bl == 0 or w >= 10) else abs(p_chase(m2, need - 6, bl - 1, 10 - w, yr) - p_chase(m2, need, bl - 1, 9 - w, yr))
            e = b.get('extras', {})
            wk = b.get('wickets', [])
            balls.append(dict(inn=ii, ov=ov, lb=lb, bat=b['batter'], ns=b['non_striker'], bowl=b['bowler'], r=b['runs']['total'], rb=b['runs']['batter'],
                              wd=int('wides' in e), nb=int('noballs' in e), by=e.get('byes', 0) + e.get('legbyes', 0),
                              w=[dict(out=x['player_out'], kind=x['kind'], bw=x['kind'] in BOWLER_KINDS) for x in wk] or None,
                              s=s, wk=w, wp=round(wpA, 4), lev=round(lev, 4), need=need, bl=bl))
    # ---- chase situation history ----
    ch = chase_hist(hist)
    for x in balls:
        if x['inn'] == 1 and x['need'] and x['need'] > 0 and 0 < x['bl'] <= 36:
            n = wins = 0
            for m, won in ch:
                if x['bl'] in m and m[x['bl']] >= x['need']: n += 1; wins += won
            x['hist'] = [n, wins]
    # ---- drama score (forward-looking): "is the next few minutes worth watching?" ----
    lg = lambda p: math.log(max(p, .005) / max(1 - p, .005))
    for k, x in enumerate(balls):
        close = 1 - abs(x['wp'] - 0.5) * 2
        win = [balls[j]['wp'] for j in range(max(0, k - 6), k + 1) if balls[j]['inn'] == x['inn']]
        swing = max(win) - min(win); lswing = max(lg(p) for p in win) - min(lg(p) for p in win)
        levN = min(1, x['lev'] / 0.3); swN = min(1, swing / 0.3); lsN = min(1, lswing / 3)
        tags = []; bonus = 0
        mine = [y for y in balls[:k + 1] if y['bowl'] == x['bowl'] and y['inn'] == x['inn']]
        streak = 0
        for y in reversed(mine):
            if y['w'] and any(z['bw'] for z in y['w']): streak += 1
            elif y['wd'] or y['nb']: continue
            else: break
        legal_in_over = sum(1 for y in balls[:k + 1] if y['inn'] == x['inn'] and y['ov'] == x['ov'] and not (y['wd'] or y['nb']))
        if streak == 2 and legal_in_over < 6: bonus += .35; tags.append('hattrick')
        if streak >= 3 and x['w'] and any(z['bw'] for z in x['w']): tags.append('hattrick_done')
        x['streak'] = streak
        # batter closing on a milestone
        cur = sum(y['rb'] for y in balls[:k + 1] if y['inn'] == x['inn'] and y['bat'] == x['bat'])
        out_now = x['w'] and any(z['out'] == x['bat'] for z in x['w'])
        if not out_now and (42 <= cur < 50 or 90 <= cur < 100): bonus += .1; tags.append('milestone')
        chase_live = x['inn'] == 1 and x['need'] and x['need'] > 0 and x['wk'] < 10 and x['bl'] > 0
        if chase_live and x['bl'] <= 12 and close > .15: bonus += .12; tags.append('finale')
        last3 = [y for y in balls[max(0, k - 4):k + 1] if y['inn'] == 1 and not (y['wd'] or y['nb'])][-3:]
        if chase_live and x['bl'] <= 12 and x['need'] <= 6 * x['bl'] and len(last3) == 3 and sum(y['rb'] for y in last3) >= 12:
            bonus += .3; tags.append('comeback')
        if swing > .18 or lswing > 1.6: tags.append('swing')
        if x['lev'] > .22: tags.append('leverage')
        dr = 100 * max(0, min(1, .4 * levN + .2 * close + .2 * swN + .2 * lsN + bonus))
        if x['inn'] == 1 and not chase_live: dr = 0
        x['dr'] = round(dr); x['tags'] = tags
    # ---- stats ----
    players = [p for ps in i['players'].values() for p in ps]
    vk = vkey(i['venue'])
    S = stats_before(hist, players, A, B, vk, yr)
    def tidy_bat(v): return {k: v[k] for k in ('all', 'venue', 'death', 'chase', 'season', 'opp')}
    out = dict(
        id=spec['file'][:-5], title=spec['title'], date=date, venue=VENUE_NAME.get(vk, i['venue']), stage=i['event'].get('stage') or f"Match {i['event'].get('match_number','')}",
        season=yr, teams=[A, B], short=spec['short'], toss=dict(winner=team(i['toss']['winner']), decision=i['toss']['decision']),
        result=dict(winner=team(i['outcome']['winner']), by=i['outcome']['by']), pom=[NAMES.get(p, p) for p in i.get('player_of_match', [])],
        target=tgt, names={p: NAMES.get(p, p) for p in players}, team_of=player_team,
        model=dict(matches=len([h for h in hist if clean(h)]), rows=n1 + n2, upto=hist[-1]['_date']),
        balls=balls,
        stats=dict(bat={k: tidy_bat(v) for k, v in S['bat'].items()}, bowl=dict(S['bowl']), h2h=S['h2h'], th=S['th'],
                   venue=dict(matches=S['venue']['matches'], firsts=S['venue']['firsts'], hichase=S['venue']['hichase']), era=S['era'],
                   rec=dict(over=nm(S['rec']['over'], 'bowler', 'batter'), lastover=S['rec']['lastover'], hattricks=len(S['rec']['hattricks']),
                            lasthat=nm(S['rec']['hattricks'][-1], 'bowler') if S['rec']['hattricks'] else None, fifty=nm(S['rec']['fifty'], 'batter'), sixes_inn=nm(S['rec']['sixes_inn'], 'batter'))),
    )
    return out

if __name__ == '__main__':
    ms = load(sys.argv[1])
    res = [build_match(ms, s) for s in SHOWCASE]
    with open(sys.argv[2], 'w', encoding='utf-8') as f: json.dump(dict(source='Cricsheet IPL ball-by-ball (cricsheet.org)', matches=res), f, separators=(',', ':'))
