from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, log_loss

st.set_page_config(page_title='Bundesliga Matchday Studio',page_icon='⚽',layout='wide')
st.markdown("""<style>
:root {color-scheme:light}
.stApp {background:linear-gradient(135deg,#f0fff6 0%,#eaf6ff 58%,#fff8e8 100%);color:#163d42}
.stApp p,.stApp li,.stApp label,.stApp span,.stApp small {color:#163d42}
.stApp h1,.stApp h2,.stApp h3 {color:#075e56!important}
[data-testid="stSidebar"] {background:linear-gradient(165deg,#06444f,#087d70)}
[data-testid="stSidebar"] p,[data-testid="stSidebar"] label,[data-testid="stSidebar"] span,[data-testid="stSidebar"] small,[data-testid="stSidebar"] h2 {color:#f4fffb!important}
[data-testid="stSidebar"] [data-baseweb="select"] *,[data-testid="stSidebar"] [role="listbox"] * {color:#163d42!important}
[data-testid="stMetric"] {background:#fff;border:1px solid #c9e8df;border-radius:18px;padding:18px;box-shadow:0 8px 22px #096b6115}
[data-testid="stMetricLabel"] * {color:#476b70!important}
[data-testid="stMetricValue"] * {color:#05796d!important}
[data-testid="stDataFrame"],div[data-testid="stPlotlyChart"] {border-radius:16px;overflow:hidden}
.stButton button,.stDownloadButton button {background:#008f7c;color:white!important;border:0;border-radius:12px;font-weight:700}
[data-baseweb="radio"] label {color:#173b41!important}
</style>""",unsafe_allow_html=True)
st.title('⚽ Bundesliga Matchday Studio')
st.caption('Recommendations • Historical performance • Match intelligence')
DATA=Path('data/bundesliga_matches.csv')
@st.cache_data
def load_data():
    d=pd.read_csv(DATA)
    required=['Date','HomeTeam','AwayTeam','FTHG','FTAG','Season','League']
    missing=[c for c in required if c not in d]
    if missing: raise ValueError('Missing columns: '+', '.join(missing))
    d['Date']=pd.to_datetime(d.Date,utc=True,errors='coerce')
    for c in ['FTHG','FTAG','Season']:
        d[c]=pd.to_numeric(d[c],errors='coerce')
    d=d.dropna(subset=required).sort_values('Date').reset_index(drop=True)
    d['Outcome']=np.select([d.FTHG>d.FTAG,d.FTHG<d.FTAG],['H','A'],default='D')
    return d
if not DATA.exists():
    st.warning('The bundled historical CSV has not been generated yet.')
    st.info('To activate real historical recommendations, run `python extract_dataset.py --start 2010 --end 2025` on a computer with internet access, then commit `data/bundesliga_matches.csv` to GitHub. No upload is needed by visitors.')
    st.stop()
try: df=load_data()
except Exception as e: st.error(str(e));st.stop()
if df.empty: st.warning('The bundled CSV contains no completed matches.');st.stop()

@st.cache_data
def standings(matches):
    records=[]
    for r in matches.itertuples():
        records.extend([(r.HomeTeam,r.FTHG,r.FTAG),(r.AwayTeam,r.FTAG,r.FTHG)])
    if not records:return pd.DataFrame()
    d=pd.DataFrame(records,columns=['Team','GF','GA'])
    d['W']=(d.GF>d.GA).astype(int);d['D']=(d.GF==d.GA).astype(int);d['L']=(d.GF<d.GA).astype(int)
    t=d.groupby('Team',as_index=False).agg(Played=('GF','size'),W=('W','sum'),D=('D','sum'),L=('L','sum'),GF=('GF','sum'),GA=('GA','sum'))
    t['GD']=t.GF-t.GA;t['Points']=3*t.W+t.D
    return t.sort_values(['Points','GD','GF'],ascending=False).reset_index(drop=True)

@st.cache_data
def features(matches):
    ratings={}; histories={};rows=[];elo_rows=[]
    for date,group in matches.groupby('Date',sort=True):
        updates=[]
        for ix,r in group.iterrows():
            h,a=r.HomeTeam,r.AwayTeam
            rh,ra=ratings.get(h,1500.),ratings.get(a,1500.)
            hp=histories.get(h,[])[-5:];ap=histories.get(a,[])[-5:]
            rows.append((ix,rh,ra,np.mean(hp) if hp else 1.,np.mean(ap) if ap else 1.))
            updates.append((h,a,r.FTHG,r.FTAG))
        for h,a,hg,ag in updates:
            rh,ra=ratings.get(h,1500.),ratings.get(a,1500.)
            expected=1/(1+10**((ra-rh-65)/400))
            actual=1 if hg>ag else .5 if hg==ag else 0
            ratings[h]=rh+20*(actual-expected);ratings[a]=ra-20*(actual-expected)
            histories.setdefault(h,[]).append(3 if hg>ag else 1 if hg==ag else 0)
            histories.setdefault(a,[]).append(3 if ag>hg else 1 if hg==ag else 0)
            elo_rows.extend([(date,h,ratings[h]),(date,a,ratings[a])])
    x=matches.join(pd.DataFrame(rows,columns=['ix','HomeElo','AwayElo','HomeForm','AwayForm']).set_index('ix'))
    x['EloGap']=x.HomeElo-x.AwayElo
    return x,ratings,histories,pd.DataFrame(elo_rows,columns=['Date','Team','Elo'])

@st.cache_resource
def model_for(x):
    cols=['HomeElo','AwayElo','HomeForm','AwayForm','EloGap']
    dates=sorted(x.Date.unique())
    if len(x)<60 or len(dates)<12:return None,None
    cutoff=dates[int(len(dates)*.8)]
    train=x[x.Date<cutoff];test=x[x.Date>=cutoff]
    if train.Outcome.nunique()<2:return None,None
    model=RandomForestClassifier(n_estimators=160,max_depth=7,min_samples_leaf=5,random_state=42)
    model.fit(train[cols],train.Outcome)
    p=model.predict_proba(test[cols]); classes=list(model.classes_)
    report={'Accuracy':accuracy_score(test.Outcome,model.predict(test[cols])),
            'Log loss':log_loss(test.Outcome,p,labels=classes),'Train matches':len(train),'Test matches':len(test)}
    model.fit(x[cols],x.Outcome)
    return model,report

league=st.sidebar.selectbox('Competition',sorted(df.League.unique()))
ldf=df[df.League==league]
season=st.sidebar.selectbox('Season',sorted(ldf.Season.unique(),reverse=True))
sdf=ldf[ldf.Season==season]
page=st.sidebar.radio('Explore',['🏠 Overview','🎯 Recommendations','🔮 Match Predictor','🏆 Standings','📈 Team Profile','🏟️ Home Advantage','📊 Model Report','🛡️ Data Health'])
x,ratings,histories,elo=features(ldf)
model,report=model_for(x)
clubs=sorted(set(ldf.HomeTeam)|set(ldf.AwayTeam))
table=standings(sdf)
if page=='🏠 Overview':
    a,b,c,d=st.columns(4)
    a.metric('Recorded matches',f'{len(ldf):,}');b.metric('Clubs',len(clubs));c.metric('Seasons',ldf.Season.nunique());d.metric('Goals',int(ldf.FTHG.sum()+ldf.FTAG.sum()))
    st.plotly_chart(px.histogram(ldf,x='Season',color='Outcome',title='Match outcomes by season',color_discrete_sequence=['#00ad8b','#ffbd4a','#4287e8']),use_container_width=True)
    st.subheader('Latest results');st.dataframe(ldf.tail(12)[['Date','HomeTeam','FTHG','FTAG','AwayTeam']],hide_index=True,use_container_width=True)
elif page=='🎯 Recommendations':
    st.header('Find your next football matchup')
    if len(table)<2:st.warning('Not enough clubs in this season.')
    else:
        team=st.selectbox('Favourite club',sorted(table.Team))
        goal=st.radio('Recommendation style',['Balanced opponent','Top performers','Attack-focused'],horizontal=True)
        other=table[table.Team!=team].copy()
        if goal=='Balanced opponent':
            mine=table[table.Team==team].iloc[0];target=mine.Points/max(mine.Played,1)
            other['Score']=-(other.Points/other.Played.clip(lower=1)-target).abs()
            reason='similar points per game'
        elif goal=='Top performers':
            other['Score']=other.Points/other.Played.clip(lower=1);reason='strong points per game'
        else:
            other['Score']=other.GF/other.Played.clip(lower=1);reason='high scoring rate'
        top=other.sort_values('Score',ascending=False).head(5)
        for i,r in enumerate(top.itertuples(),1):st.markdown(f'### {i}. {r.Team}\n{reason.capitalize()} · {r.Points} points · {r.GF} goals')
        st.plotly_chart(px.bar(top,x='Team',y='Points',color='GF',color_continuous_scale='Tealgrn'),use_container_width=True)
        st.caption('These are explainable historical rankings, not guaranteed results.')
elif page=='🔮 Match Predictor':
    st.header('Win / draw / loss forecast')
    if model is None:st.warning('More historical matches are needed to train the model.')
    else:
        c1,c2=st.columns(2)
        home=c1.selectbox('Home club',clubs)
        away=c2.selectbox('Away club',clubs,index=min(1,len(clubs)-1))
        if home==away:st.warning('Choose different teams.')
        else:
            h,a=ratings.get(home,1500.),ratings.get(away,1500.)
            hp=np.mean(histories.get(home,[])[-5:]) if histories.get(home) else 1.
            ap=np.mean(histories.get(away,[])[-5:]) if histories.get(away) else 1.
            X=pd.DataFrame([{'HomeElo':h,'AwayElo':a,'HomeForm':hp,'AwayForm':ap,'EloGap':h-a}])
            p=dict(zip(model.classes_,model.predict_proba(X)[0]))
            a1,a2,a3=st.columns(3)
            a1.metric('Home win',f'{p.get("H",0):.1%}');a2.metric('Draw',f'{p.get("D",0):.1%}');a3.metric('Away win',f'{p.get("A",0):.1%}')
            st.plotly_chart(px.bar(x=['Home win','Draw','Away win'],y=[p.get(k,0) for k in ['H','D','A']],labels={'x':'Result','y':'Probability'},range_y=[0,1]),use_container_width=True)
            st.caption('Forecast uses the latest data, not historical team states at a selected past matchday.')
elif page=='🏆 Standings':
    st.header('Season table')
    if 'Matchday' in sdf and sdf.Matchday.notna().any():
        md=st.slider('Through matchday',1,int(sdf.Matchday.max()),int(sdf.Matchday.max()))
        table=standings(sdf[sdf.Matchday<=md])
    st.dataframe(table,hide_index=True,use_container_width=True)
    st.caption('Simplified tie-breaks: points, goal difference, goals scored.')
elif page=='📈 Team Profile':
    team=st.selectbox('Club',clubs)
    st.plotly_chart(px.line(elo[elo.Team==team],x='Date',y='Elo',title=f'{team}: Elo strength'),use_container_width=True)
    recent=ldf[(ldf.HomeTeam==team)|(ldf.AwayTeam==team)].tail(10)
    st.dataframe(recent[['Date','HomeTeam','FTHG','FTAG','AwayTeam']],hide_index=True,use_container_width=True)
elif page=='🏟️ Home Advantage':
    rates=ldf.groupby('Season').Outcome.agg(Matches='size',HomeWinRate=lambda x:100*(x=='H').mean()).reset_index()
    rates['Period']=np.where(rates.Season==2020,'2020/21','Other seasons')
    st.plotly_chart(px.bar(rates,x='Season',y='HomeWinRate',color='Period',color_discrete_map={'2020/21':'#f97316','Other seasons':'#00a886'},title='Observed home-win rates (%)'),use_container_width=True)
    st.dataframe(rates,hide_index=True,use_container_width=True)
elif page=='📊 Model Report':
    st.header('Chronological holdout evaluation')
    if report is None:st.warning('Insufficient training data.')
    else:
        for key,value in report.items():st.metric(key,f'{value:.3f}' if isinstance(value,float) else value)
        st.caption('This baseline is not calibrated or validated against official tables.')
else:
    st.header('Data quality and coverage')
    st.metric('Completed match rows',len(ldf));st.metric('Missing values',int(ldf[['Date','FTHG','FTAG']].isna().sum().sum()))
    coverage=ldf.groupby('Season').size().reset_index(name='Completed matches')
    coverage['306-match season']=coverage['Completed matches']==306
    st.dataframe(coverage,hide_index=True,use_container_width=True)
    st.caption('Incomplete seasons may be current seasons, API gaps, or data-quality issues. Investigate before modeling.')
