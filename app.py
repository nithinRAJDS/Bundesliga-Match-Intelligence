"""Bundesliga Elite | preloaded-data football intelligence Streamlit app."""
from pathlib import Path
import base64
import math
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, log_loss

ROOT = Path(__file__).resolve().parent
def locate_dataset():
    """Accept both GitHub root and data/ layouts without silently inventing records."""
    filename = 'bundesliga_matches_2010_2025.csv'
    candidates = [ROOT / 'data' / filename, ROOT / filename,
                  ROOT.parent / 'data' / filename]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        'Historical CSV not found in the deployed GitHub repository. '
        'Upload data/bundesliga_matches_2010_2025.csv alongside app.py. '
        'Checked: ' + ', '.join(str(p) for p in candidates)
    )

DATA = None
FEATURES = ['home_elo', 'away_elo', 'elo_gap', 'home_form', 'away_form', 'home_gf', 'away_gf', 'home_ga', 'away_ga']
NAV = ['🏟️ Command Center', '🎯 Club Recommender', '🔮 Match Predictor', '🏆 Time Machine',
       '📈 Team Intelligence', '🏠 Home Advantage', '📊 Model Lab', '🛡️ Data Health']
st.set_page_config(page_title='Bundesliga Elite | Football Intelligence', page_icon='⚽', layout='wide', initial_sidebar_state='expanded')


def theme():
    st.markdown('''<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Outfit:wght@500;600;700;800&display=swap');
    :root{color-scheme:dark}
    html,body,[class*="css"],.stApp{font-family:'DM Sans',sans-serif!important}
    .stApp{background:radial-gradient(ellipse at 80% -10%,#123b48 0%,#081b2c 48%,#071523 100%);color:#e9f4fb}
    .stApp h1,.stApp h2,.stApp h3,.stApp h4{font-family:'Outfit',sans-serif!important;color:#f7fcff!important;letter-spacing:-.035em}
    .stApp p,.stApp label,.stApp li,.stApp span{color:#d5e6ef}
    [data-testid="stSidebar"]{background:linear-gradient(180deg,#071b2c,#103448);border-right:1px solid #245068}
    [data-testid="stSidebar"] p,[data-testid="stSidebar"] span,[data-testid="stSidebar"] label{color:#e5f5fa!important}
    [data-testid="stSidebar"] [data-baseweb="select"] *{color:#f4ffff!important}
    div[data-testid="stMetric"]{background:linear-gradient(135deg,#143448,#0c2738);border:1px solid #2b566a;border-radius:18px;padding:19px 20px;box-shadow:0 14px 28px #00000022}
    div[data-testid="stMetricLabel"] *{color:#b6d1dc!important}
    div[data-testid="stMetricValue"] *{color:#5df2bf!important;font-family:'Outfit',sans-serif!important}
    [data-testid="stDataFrame"],div[data-testid="stPlotlyChart"]{border-radius:16px;overflow:hidden;border:1px solid #284b5e}
    .stButton button,.stDownloadButton button{background:linear-gradient(110deg,#16c997,#14a6bd)!important;color:#052536!important;border:none!important;border-radius:12px!important;font-weight:800!important}
    .stButton button:hover{filter:brightness(1.13)}
    div[data-baseweb="select"]>div,div[data-baseweb="input"]>div{background:#133548!important;border-color:#3c6373!important}
    [data-testid="stRadio"] label{color:#d7edf3!important}
    .hero{border-radius:22px;padding:48px 36px;background-size:cover;background-position:center;min-height:240px;box-shadow:0 18px 38px #0006;border:1px solid #3a6574;margin-bottom:20px}
    .hero .eyebrow{color:#73ffcb;font-size:13px;font-weight:800;letter-spacing:.16em;text-transform:uppercase}
    .hero h1{font-size:clamp(2rem,4vw,3.4rem);line-height:1.07;margin:8px 0;color:white!important}
    .hero p{color:#e0f7ff!important;max-width:660px;font-size:16px}
    .pill{display:inline-block;padding:6px 12px;border-radius:100px;background:#123e43;color:#73ffcb!important;font-weight:700;font-size:12px;border:1px solid #267c70}
    </style>''', unsafe_allow_html=True)


def hero():
    img = ROOT / 'assets' / 'stadium_hero.png'
    encoded = base64.b64encode(img.read_bytes()).decode() if img.exists() else ''
    background = f'linear-gradient(90deg,rgba(5,21,34,.96),rgba(5,24,36,.73) 57%,rgba(5,25,39,.30)),url(data:image/png;base64,{encoded})' if encoded else 'linear-gradient(90deg,#09273b,#155963)'
    st.markdown(f'''<div class="hero" style="background-image:{background}"><div class="eyebrow">⚡ Football intelligence platform</div><h1>BUNDESLIGA<br>ELITE STUDIO</h1><p>Discover matchups. Compare clubs. Decode 16 seasons of German football with transparent, data-driven insights.</p><span class="pill">● HISTORICAL DATA LOADED</span></div>''', unsafe_allow_html=True)


def chart(fig):
    fig.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                      font=dict(color='#d6eaf2',family='DM Sans'), margin=dict(l=10,r=12,t=52,b=15),
                      legend=dict(orientation='h',y=-.22), colorway=['#59e6b2','#5aa9ff','#ffbf69','#f7809e'])
    st.plotly_chart(fig,use_container_width=True)


@st.cache_data(show_spinner=False)
def load_data():
    d=pd.read_csv(locate_dataset())
    expected=['match_id','league','season','matchday','date_time','team1','team2','goals_t1','goals_t2','is_finished']
    missing=[c for c in expected if c not in d.columns]
    if missing:raise ValueError('Missing columns: '+', '.join(missing))
    d['date_time']=pd.to_datetime(d.date_time,errors='coerce')
    for c in ['goals_t1','goals_t2','matchday']:
        d[c]=pd.to_numeric(d[c],errors='coerce')
    d=d[d.is_finished.astype(str).str.lower().eq('true')]
    d=d.dropna(subset=['date_time','team1','team2','goals_t1','goals_t2','matchday','season','league'])
    d=d[(d.goals_t1>=0)&(d.goals_t2>=0)&(d.team1!=d.team2)]
    d=d.drop_duplicates('match_id').sort_values(['date_time','match_id']).reset_index(drop=True)
    d['outcome']=np.select([d.goals_t1>d.goals_t2,d.goals_t1<d.goals_t2],['H','A'],default='D')
    d['goals_total']=d.goals_t1+d.goals_t2
    return d


def standings(matches):
    if matches.empty:return pd.DataFrame(columns=['Pos','Team','P','W','D','L','GF','GA','GD','Pts'])
    h=pd.DataFrame({'Team':matches.team1,'GF':matches.goals_t1,'GA':matches.goals_t2})
    a=pd.DataFrame({'Team':matches.team2,'GF':matches.goals_t2,'GA':matches.goals_t1})
    d=pd.concat([h,a],ignore_index=True)
    d['W']=(d.GF>d.GA).astype(int);d['D']=(d.GF==d.GA).astype(int);d['L']=(d.GF<d.GA).astype(int)
    t=d.groupby('Team',as_index=False).agg(P=('GF','size'),W=('W','sum'),D=('D','sum'),L=('L','sum'),GF=('GF','sum'),GA=('GA','sum'))
    t['GD']=t.GF-t.GA;t['Pts']=3*t.W+t.D
    t=t.sort_values(['Pts','GD','GF','Team'],ascending=[False,False,False,True]).reset_index(drop=True)
    t.insert(0,'Pos',np.arange(1,len(t)+1))
    return t[['Pos','Team','P','W','D','L','GF','GA','GD','Pts']]


@st.cache_data(show_spinner=False)
def history_features(matches):
    """Build pre-kickoff Elo and form features. Equal kickoff timestamps share pre-match state."""
    ratings={};recent={};rows=[];traces=[]
    for dt,group in matches.groupby('date_time',sort=True):
        updates=[]
        for ix,r in group.iterrows():
            h,a=r.team1,r.team2
            eh,ea=ratings.get(h,1500.),ratings.get(a,1500.)
            hr,ar=recent.get(h,[])[-5:],recent.get(a,[])[-5:]
            def avg(hist,idx,default):return float(np.mean([x[idx] for x in hist])) if hist else default
            rows.append((ix,eh,ea,eh-ea,avg(hr,0,1),avg(ar,0,1),avg(hr,1,1.4),avg(ar,1,1.4),avg(hr,2,1.4),avg(ar,2,1.4)))
            updates.append((h,a,int(r.goals_t1),int(r.goals_t2)))
        for h,a,hg,ag in updates:
            eh,ea=ratings.get(h,1500.),ratings.get(a,1500.)
            expected=1/(1+10**((ea-eh-65)/400))
            actual=1 if hg>ag else .5 if hg==ag else 0
            delta=20*(actual-expected)
            ratings[h]=eh+delta;ratings[a]=ea-delta
            recent.setdefault(h,[]).append((3 if hg>ag else 1 if hg==ag else 0,hg,ag))
            recent.setdefault(a,[]).append((3 if ag>hg else 1 if hg==ag else 0,ag,hg))
            traces.extend([(dt,h,ratings[h]),(dt,a,ratings[a])])
    f=pd.DataFrame(rows,columns=['idx']+FEATURES).set_index('idx')
    enriched=matches.join(f)
    return enriched,ratings,recent,pd.DataFrame(traces,columns=['Date','Team','Elo'])


@st.cache_resource(show_spinner=False)
def train_model(x):
    dates=sorted(x.date_time.unique())
    if len(dates)<20 or len(x)<100:return None,None
    cutoff=dates[int(len(dates)*.8)]
    train=x[x.date_time<cutoff];test=x[x.date_time>=cutoff]
    if train.outcome.nunique()!=3:return None,None
    model=HistGradientBoostingClassifier(max_iter=140,max_leaf_nodes=15,l2_regularization=8,random_state=42)
    model.fit(train[FEATURES],train.outcome)
    p=model.predict_proba(test[FEATURES]);pred=model.predict(test[FEATURES]);classes=list(model.classes_)
    onehot=np.column_stack([(test.outcome.to_numpy()==c).astype(float) for c in classes])
    metrics={'accuracy':accuracy_score(test.outcome,pred),'log_loss':log_loss(test.outcome,p,labels=classes),
             'brier':float(np.mean(np.sum((p-onehot)**2,axis=1))),'train':len(train),'test':len(test),
             'cutoff':str(pd.Timestamp(cutoff).date())}
    report=test[['date_time','team1','team2','outcome']].copy()
    for i,c in enumerate(classes):report['p_'+c]=p[:,i]
    model.fit(x[FEATURES],x.outcome)
    return model,(metrics,report)


def latest_features(home,away,ratings,recent):
    def stat(team):
        rows=recent.get(team,[])[-5:]
        return (ratings.get(team,1500.),
                float(np.mean([r[0] for r in rows])) if rows else 1.,
                float(np.mean([r[1] for r in rows])) if rows else 1.4,
                float(np.mean([r[2] for r in rows])) if rows else 1.4)
    h,a=stat(home),stat(away)
    return pd.DataFrame([[h[0],a[0],h[0]-a[0],h[1],a[1],h[2],a[2],h[3],a[3]]],columns=FEATURES)


def scoreline_matrix(home,away,subset):
    """Illustrative independent Poisson scores from historical team scoring/conceding rates."""
    league_home=max(float(subset.goals_t1.mean()),.2);league_away=max(float(subset.goals_t2.mean()),.2)
    hh=subset[subset.team1==home];aa=subset[subset.team2==away]
    if len(hh)<3 or len(aa)<3:return None
    lam_h=np.clip((hh.goals_t1.mean()/league_home)*(aa.goals_t1.mean()/league_home)*league_home,.2,4.5)
    lam_a=np.clip((aa.goals_t2.mean()/league_away)*(hh.goals_t2.mean()/league_away)*league_away,.2,4.5)
    def pois(k,lam):return math.exp(-lam)*lam**k/math.factorial(k)
    return np.array([[pois(i,lam_h)*pois(j,lam_a)*100 for j in range(6)] for i in range(6)])


theme()
try:df=load_data()
except Exception as e:st.error(f'Unable to read bundled dataset: {e}');st.stop()
if df.empty:st.error('No valid completed matches in the bundled CSV.');st.stop()
st.sidebar.markdown('## ⚽ BUNDESLIGA ELITE')
st.sidebar.caption('PRELOADED • NO API OR DATABASE REQUIRED')
league=st.sidebar.selectbox('Competition',sorted(df.league.unique()))
ldf=df[df.league==league].copy().reset_index(drop=True)
seasons=sorted(ldf.season.unique(),reverse=True)
season=st.sidebar.selectbox('Season',seasons)
sdf=ldf[ldf.season==season]
page=st.sidebar.radio('EXPLORE',NAV)
st.sidebar.markdown('---')
st.sidebar.caption(f'{len(ldf):,} matches · {len(seasons)} seasons')
clubs=sorted(set(ldf.team1)|set(ldf.team2))
current_clubs=sorted(set(sdf.team1)|set(sdf.team2))
table=standings(sdf)

if page==NAV[0]:
    hero()
    a,b,c,d=st.columns(4)
    a.metric('Matches in league',f'{len(ldf):,}')
    b.metric('Seasons',len(seasons))
    c.metric('Teams across history',len(clubs))
    d.metric('Goals in selected season',f'{int(sdf.goals_total.sum()):,}')
    c1,c2=st.columns([1.5,1])
    with c1:
        fig=px.histogram(ldf,x='season',color='outcome',category_orders={'season':sorted(ldf.season.unique())},
                         title='Match outcomes across seasons',labels={'season':'Season','outcome':'Result'},
                         color_discrete_map={'H':'#59e6b2','D':'#ffbf69','A':'#5aa9ff'})
        chart(fig)
    with c2:
        counts=sdf.outcome.value_counts().reindex(['H','D','A'],fill_value=0)
        fig=go.Figure(go.Pie(labels=['Home wins','Draws','Away wins'],values=counts.values,hole=.67,
                             marker_colors=['#59e6b2','#ffbf69','#5aa9ff']))
        fig.update_layout(title=f'{season} results breakdown')
        chart(fig)
    st.subheader('🏆 Season leaders')
    st.dataframe(table.head(6),hide_index=True,use_container_width=True)

elif page==NAV[1]:
    st.header('🎯 Matchup & club recommendations')
    st.write('Choose a favourite club and a discovery goal. Recommendations use **actual results** from the selected season.')
    a,b=st.columns(2)
    team=a.selectbox('My club',current_clubs)
    goal=b.selectbox('I want to find',['Competitive rivals','Top performing clubs','High-scoring clubs','Strong defenses'])
    candidates=table[table.Team!=team].copy()
    base=table[table.Team==team].iloc[0]
    if goal=='Competitive rivals':
        candidates['Match Score']=-(candidates.Pts/candidates.P.clip(lower=1)-base.Pts/max(base.P,1)).abs()
        reason='Similar points per game to your club'
    elif goal=='Top performing clubs':
        candidates['Match Score']=candidates.Pts/candidates.P.clip(lower=1)
        reason='Highest points earned per game'
    elif goal=='High-scoring clubs':
        candidates['Match Score']=candidates.GF/candidates.P.clip(lower=1)
        reason='Highest goals scored per game'
    else:
        candidates['Match Score']=-(candidates.GA/candidates.P.clip(lower=1))
        reason='Fewest goals conceded per game'
    top=candidates.sort_values('Match Score',ascending=False).head(5)
    st.markdown(f'<span class="pill">{reason}</span>',unsafe_allow_html=True)
    for idx,r in enumerate(top.itertuples(),1):
        st.markdown(f'**{idx:02d}. {r.Team}**  &nbsp; · &nbsp; {r.Pts} pts &nbsp; · &nbsp; {r.GF} goals &nbsp; · &nbsp; {r.GD:+.0f} GD',unsafe_allow_html=True)
    chart(px.bar(top,x='Team',y='Pts',color='GF',color_continuous_scale=['#0c3a50','#21d6a0'],title='Recommended clubs: points and scoring'))
    st.caption('These are explainable, historical rankings. They are not personalized user-behavior recommendations or guaranteed future outcomes.')

elif page==NAV[2]:
    st.header('🔮 Match outcome intelligence')
    st.write('Probabilities come from a model trained on **pre-match Elo and recent form**. The score grid is a separate illustrative Poisson estimate.')
    a,b=st.columns(2)
    home=a.selectbox('Home club',current_clubs)
    away=b.selectbox('Away club',current_clubs,index=min(1,len(current_clubs)-1))
    if home==away:st.warning('Select different teams.')
    else:
        with st.spinner('Calculating team strength and matchup probabilities...'):
            x,ratings,recent,_=history_features(ldf)
            model,evaluation=train_model(x)
        if model is None:st.warning('Not enough historical data for training.')
        else:
            probs=dict(zip(model.classes_,model.predict_proba(latest_features(home,away,ratings,recent))[0]))
            c1,c2,c3=st.columns(3)
            c1.metric('HOME WIN',f'{probs.get("H",0):.1%}')
            c2.metric('DRAW',f'{probs.get("D",0):.1%}')
            c3.metric('AWAY WIN',f'{probs.get("A",0):.1%}')
            chart(px.bar(x=['Home','Draw','Away'],y=[probs.get(k,0) for k in ['H','D','A']],
                         labels={'x':'Outcome','y':'Probability'},range_y=[0,1],title='Predicted result probabilities',
                         color=['Home','Draw','Away'],color_discrete_map={'Home':'#59e6b2','Draw':'#ffbf69','Away':'#5aa9ff'}))
        mat=scoreline_matrix(home,away,ldf)
        if mat is not None:
            chart(px.imshow(mat,x=list(range(6)),y=list(range(6)),color_continuous_scale='Teal',
                            labels={'x':'Away goals','y':'Home goals','color':'Probability %'},
                            title='Scoreline probability grid (0–5 goals)'))
            st.caption('Scoreline cells are independent Poisson approximations. Probabilities outside the displayed grid are not shown.')
        st.info('Forecast uses the latest recorded team form. Changing the season filter changes the club list, not the forecast cutoff.')

elif page==NAV[3]:
    st.header('🏆 Time Machine Standings')
    md=st.slider('Table after matchday',1,int(sdf.matchday.max()),int(sdf.matchday.max()))
    snap=sdf[sdf.matchday<=md]
    t=standings(snap)
    st.dataframe(t,hide_index=True,use_container_width=True)
    chart(px.bar(t.head(10),x='Team',y='Pts',color='GD',color_continuous_scale=['#f0808f','#2fe1b0'],title='Top 10 points at this matchday'))
    st.caption('Standings use points, goal difference, and goals scored. Official deductions and further tie-breaks are not represented.')

elif page==NAV[4]:
    st.header('📈 Team intelligence')
    team=st.selectbox('Club',current_clubs)
    x,ratings,recent,elo=history_features(ldf)
    e=elo[elo.Team==team]
    c1,c2,c3=st.columns(3)
    c1.metric('Current calculated Elo',f'{ratings.get(team,1500):.0f}')
    played=ldf[(ldf.team1==team)|(ldf.team2==team)]
    c2.metric('Recorded matches',len(played))
    c3.metric('Recent form (pts/game)',f'{np.mean([z[0] for z in recent.get(team,[])[-5:]]):.2f}' if recent.get(team) else 'N/A')
    chart(px.line(e,x='Date',y='Elo',title=f'{team} • Elo strength over time'))
    st.subheader('Last 10 results')
    st.dataframe(played.tail(10)[['date_time','team1','goals_t1','goals_t2','team2']],hide_index=True,use_container_width=True)
    home=played[played.team1==team];away=played[played.team2==team]
    perf=pd.DataFrame({'Venue':['Home','Away'],'Win rate':[100*(home.outcome=='H').mean() if len(home) else 0,100*(away.outcome=='A').mean() if len(away) else 0]})
    chart(px.bar(perf,x='Venue',y='Win rate',color='Venue',title='Historical win rate by venue (%)'))

elif page==NAV[5]:
    st.header('🏠 Home advantage laboratory')
    rate=ldf.groupby('season').agg(Matches=('outcome','size'),HomeWin=('outcome',lambda v:100*(v=='H').mean()),
                                   Draw=('outcome',lambda v:100*(v=='D').mean()),AwayWin=('outcome',lambda v:100*(v=='A').mean())).reset_index()
    rate['Era']=np.where(rate.season=='2020/2021','2020/21','Other seasons')
    chart(px.bar(rate,x='season',y='HomeWin',color='Era',color_discrete_map={'2020/21':'#ffbf69','Other seasons':'#59e6b2'},title='Home-win percentage across seasons'))
    chart(px.line(rate,x='season',y=['HomeWin','Draw','AwayWin'],markers=True,title='Result distribution trend (%)'))
    st.caption('2020/21 is highlighted for comparison. Attendance and closed-door status are not present in these CSV files, so fan-presence effects cannot be isolated.')

elif page==NAV[6]:
    st.header('📊 Model lab • honest evaluation')
    x,_,_,_=history_features(ldf)
    model,evaluation=train_model(x)
    if evaluation is None:st.warning('Insufficient training data.')
    else:
        metrics,report=evaluation
        a,b,c=st.columns(3)
        a.metric('Holdout accuracy',f'{metrics["accuracy"]:.1%}')
        b.metric('Multiclass log loss',f'{metrics["log_loss"]:.3f}')
        c.metric('Multiclass Brier',f'{metrics["brier"]:.3f}')
        st.caption(f'{metrics["train"]:,} training matches · {metrics["test"]:,} holdout matches · Test starts {metrics["cutoff"]}')
        st.subheader('Holdout predictions')
        st.dataframe(report.tail(40),hide_index=True,use_container_width=True)
        st.download_button('Download predictions CSV',report.to_csv(index=False).encode('utf-8'),'model_holdout_predictions.csv','text/csv')
        st.info('Model hyperparameters are illustrative and were not tuned on a separate validation period. Probabilities have not been calibrated.')

else:
    st.header('🛡️ Data integrity')
    a,b,c=st.columns(3)
    a.metric('Valid completed matches',f'{len(ldf):,}')
    b.metric('Duplicate match IDs',int(ldf.match_id.duplicated().sum()))
    c.metric('Missing score cells',int(ldf[['goals_t1','goals_t2']].isna().sum().sum()))
    coverage=ldf.groupby('season').agg(Matches=('match_id','size'),Matchdays=('matchday','nunique'),Teams=('team1','nunique')).reset_index()
    coverage['Exactly 306 matches']=coverage.Matches.eq(306)
    st.dataframe(coverage,hide_index=True,use_container_width=True)
    st.caption('Data files were supplied by the user. A 306-match count alone does not prove results agree with official tables.')
    st.download_button('Download selected league-season CSV',sdf.to_csv(index=False).encode('utf-8'),'bundesliga_filtered.csv','text/csv')

st.markdown('---')
st.caption('Bundesliga Elite Studio · Built with your supplied historical CSV files · No database connection required')
