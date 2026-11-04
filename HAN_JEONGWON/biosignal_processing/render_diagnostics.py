from pathlib import Path
import json,hashlib,math,argparse
import pandas as pd
import numpy as np
from reportlab.graphics.shapes import Drawing,Rect,Line,String,PolyLine,Circle
from reportlab.graphics import renderSVG,renderPDF
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

parser=argparse.ArgumentParser(description='Render existing signal examples without exporting patient identifiers.')
parser.add_argument('--source-dir',required=True,help='Private v2 result directory containing examples and quality.')
parser.add_argument('--output-dir',required=True)
parser.add_argument('--font-path',default='C:/Windows/Fonts/malgun.ttf',help='Korean TrueType font path.')
args=parser.parse_args();SOURCE=Path(args.source_dir);OUT=Path(args.output_dir);OUT.mkdir(parents=True,exist_ok=True)
FONT='Malgun';pdfmetrics.registerFont(TTFont(FONT,args.font_path))
C={'ink':'#17293C','muted':'#596879','grid':'#DDE3EA','raw':'#8793A3','strict':'#225F99','online':'#B47A21','base':'#408252','warm':'#FFF1D8','none':'#D9DFE6'}
def color(x):return HexColor(C.get(x,x))
def txt(d,x,y,t,size=16,fill='ink',anchor='start'):
 d.add(String(x,y,str(t),fontName=FONT,fontSize=size,fillColor=color(fill),textAnchor=anchor))
def line(d,x1,y1,x2,y2,fill='grid',width=1,dash=None):d.add(Line(x1,y1,x2,y2,strokeColor=color(fill),strokeWidth=width,strokeDashArray=dash))
def rect(d,x,y,w,h,fill):d.add(Rect(x,y,w,h,fillColor=color(fill),strokeColor=None))
def new(w,h,title,sub):
 d=Drawing(w,h);rect(d,0,0,w,h,'#FFFFFF');txt(d,40,h-49,title,27);txt(d,40,h-83,sub,16,'muted');return d
def save(d,name,desc):
 p=OUT/(name+'.svg');renderSVG.drawToFile(d,str(p));s=p.read_text(encoding='utf-8')
 s=s.replace('<svg ', '<svg role="img" aria-label="'+desc+'" ',1).replace('font-family: Malgun;', 'font-family: Malgun Gothic, Apple SD Gothic Neo, Noto Sans KR, sans-serif;')
 p.write_text(s,encoding='utf-8');renderPDF.drawToFile(d,str(OUT/(name+'.pdf')))
def plot(d,g,x,y,w,h,fields,residual=False):
 vals=np.concatenate([g[f].dropna().to_numpy(float) for f,_,_ in fields]);lo,hi=float(vals.min()),float(vals.max())
 if residual:lo,hi=-max(abs(lo),abs(hi))*1.12,max(abs(lo),abs(hi))*1.12
 else:pad=max((hi-lo)*.14,.01);lo-=pad;hi+=pad
 n=len(g);px=lambda i:x+w*i/(n-1);py=lambda v:y+h*(v-lo)/(hi-lo)
 if not residual:
  # First two samples have insufficient preparation for strict output.
  rect(d,px(0),y,px(1.5)-px(0),h,'warm')
 for j in range(5):
  v=lo+(hi-lo)*j/4;yy=py(v);line(d,x,yy,x+w,yy)
  txt(d,x-12,yy-5,f'{v:.1f}',14,'muted','end')
 if residual:line(d,x,py(0),x+w,py(0),'muted',1.3,[4,4])
 line(d,x,y,x+w,y,'muted');line(d,x,y,x,y+h,'muted')
 ticks=sorted(set([0,12,24,36,n-1])) if n>36 else [0,n-1]
 for i in ticks:
  if i<n:txt(d,px(i),y-25,str(i),14,'muted','middle')
 txt(d,x+w,y-48,'구간 시작 후 경과 시간 (분)',14,'muted','end')
 for field,col,dash in fields:
  pts=[]
  def flush():
   if len(pts)>=4:d.add(PolyLine(pts,strokeColor=color(col),strokeWidth=1.4 if col=='raw' else 2.3,strokeDashArray=dash,fillColor=None))
  for i,v in enumerate(g[field]):
   if pd.isna(v):flush();pts=[]
   else:pts.extend([px(i),py(v)])
  flush()
 if not residual:
  for i in np.flatnonzero(g.online_provisional.to_numpy(bool)):
   d.add(Circle(px(i),py(g.online_trend.iloc[i]),4.5,fillColor=color('online'),strokeColor=color('ink'),strokeWidth=.6))

data=pd.read_csv(SOURCE/'examples/signal_examples.csv')
groups=[(c,data.loc[data.output_channel.eq(c)].reset_index(drop=True)) for c in ['gateway_channel_1','gateway_channel_3']]
metrics=[]
d=new(1440,1020,'원본·필터 추세와 잔차를 함께 확인','기존 실제 연속 구간 사용 · 채널별 생체신호 대응·단위 미확정 · 패널별 세로축 범위가 다름')
for i,(label,col,dash) in enumerate([('원본','raw',None),('엄격 필터','strict',None),('초기 추정 포함 추세','online',[7,4]),('과거 기준선','base',[3,4])]):
 x=42+i*315;line(d,x,897,x+35,897,col,2,dash);txt(d,x+45,891,label,17)
txt(d,42,856,'연한 황색 = 준비 표본 부족 구간 / 원형 표식 = 초기 추정 출력',16,'muted')
for j,(channel,g) in enumerate(groups):
 t=pd.to_datetime(g.event_time)
 assert t.diff().dt.total_seconds().dropna().eq(60).all()
 assert g.patient_id.nunique()==1 and g.segment_id.nunique()==1
 assert np.allclose(g.raw_value-g.online_trend,g.residual_raw_minus_online,equal_nan=True)
 assert g.loc[g.online_provisional,'smoothed'].isna().all()
 x=115+j*700
 txt(d,x,809,channel+' / 동일 구간 '+str(len(g))+'개 관측',19)
 plot(d,g,x,500,590,275,[('raw_value','raw',None),('smoothed','strict',None),('online_trend','online',[7,4]),('historical_baseline','base',[3,4])])
 txt(d,x,405,'잔차 = 원본 - 초기 추정 포함 추세',17)
 plot(d,g,x,210,590,170,[('residual_raw_minus_online','strict',None)],True)
 rms=math.sqrt(float(np.square(g.residual_raw_minus_online).mean()))
 metrics.append({'channel':channel,'samples':len(g),'elapsed_minutes':len(g)-1,'provisional_samples':int(g.online_provisional.sum()),'residual_rms':rms})
txt(d,42,108,'잔차는 원본과 추세의 차이입니다. 측정 오류나 실제 환자 이상을 확정한 값이 아닙니다.',17)
txt(d,42,73,'각 패널은 서로 다른 관측 구간일 수 있습니다. 평활화는 급변을 줄일 수 있으므로 원본을 함께 확인합니다.',16,'muted')
txt(d,42,39,'예시는 결측 없는 연속 구간입니다. 결측·단절 처리의 증거는 별도 검증 기록에서 확인합니다.',15,'muted')
save(d,'01_signal_detail','수치 채널1과 채널3의 원본, 필터 추세, 초기 추정 및 잔차')

summary=pd.read_csv(SOURCE/'quality/channel_summary.csv');d=new(1440,840,'채널별 처리 출력의 가용 상태','분모: 채널별 환자·시각 통합표 180,000행 · 출력 상태 비율이며 정확도나 정상·위험 비율이 아님')
for i,(label,col) in enumerate([('엄격 필터 출력 있음','strict'),('초기 추정만 있음','online'),('미출력','none')]):
 x=45+i*460;rect(d,x,697,25,16,col);txt(d,x+36,695,label,18)
left,width=270,1080
for pct in [0,25,50,75,100]:
 xx=left+width*pct/100;line(d,xx,244,xx,653);txt(d,xx,217,str(pct)+'%',16,'muted','middle')
rows=[]
for i,r in summary.iterrows():
 total=int(r.input_rows);strict=int(r.filtered_rows);warm=int(r.online_provisional_rows);missing=total-int(r.online_rows)
 assert strict+warm==int(r.online_rows) and strict+warm+missing==total
 y=600-i*94;txt(d,left-24,y+14,str(r.channel),18,'ink','end');offset=0
 for count,col in [(strict,'strict'),(warm,'online'),(missing,'none')]:
  ww=width*count/total;rect(d,left+offset,y,ww,48,col)
  txt(d,left+offset+ww/2,y+18,f'{count/total:.1%}',16,'#FFFFFF' if col=='strict' else 'ink','middle');offset+=ww
 txt(d,left,y-24,f'厳격 {strict:,}  /  초기 추정만 {warm:,}  /  미출력 {missing:,}'.replace('厳','엄'),15,'muted')
 rows.append({'channel':str(r.channel),'denominator':total,'strict_output':strict,'provisional_only':warm,'no_output':missing})
txt(d,42,153,'엄격 출력과 초기 추정만 있는 출력은 서로 겹치지 않습니다. 세 구분의 합은 채널별 전체 시각 수입니다.',17)
txt(d,42,112,'미출력은 결측·충돌·품질 부적합·채널2의 보고 단위 누락 등으로 계산하지 않은 시각입니다.',16,'muted')
txt(d,42,75,'초기 추정은 준비 표본이 부족한 유효 관측입니다. 빈칸을 채운 값이 아니며 임상 신뢰도를 보장하지 않습니다.',16,'muted')
txt(d,42,38,'채널2의 상태 분포 원인은 단위·품질·구간 경계를 추가로 확인해야 합니다. 채널 간 성능 비교로 해석하지 않습니다.',15,'muted')
save(d,'02_output_availability','채널별 엄격 출력, 초기 추정만 있는 출력, 미출력의 비율과 건수')
d=new(1440,650,'필터 시작 구간 확대: 초기 추정과 엄격 출력을 구분','위 상세 그래프와 같은 구간의 첫 12개 표본만 확대 · 표시 범위 0~11분 · 세로축 범위는 패널별로 다름')
for i,(label,col,dash) in enumerate([('원본','raw',None),('엄격 필터','strict',None),('초기 추정 포함 추세','online',[7,4]),('과거 기준선','base',[3,4])]):
 x=42+i*315;line(d,x,524,x+35,524,col,2,dash);txt(d,x+45,518,label,17)
for j,(channel,g) in enumerate(groups):
 x=115+j*700;txt(d,x,476,channel+' / 시작 구간 확대',19)
 plot(d,g.iloc[:12].reset_index(drop=True),x,181,590,260,[('raw_value','raw',None),('smoothed','strict',None),('online_trend','online',[7,4]),('historical_baseline','base',[3,4])])
txt(d,42,88,'연한 황색 구간의 원형 표식은 초기 추정입니다. 엄격 경로는 연속 유효 표본 3개가 모인 후 출력합니다.',17)
txt(d,42,50,'선이 시작되지 않은 부분은 출력 부재이며 0이 아닙니다. 두 경로의 초기 차이는 이후에도 일부 남을 수 있습니다.',16,'muted')
save(d,'03_startup_zoom','같은 예시 구간 첫 12개 표본의 원본, 초기 추정과 엄격 출력 확대')
provenance={'scope':'signal processing visualization only; no patient identifiers or timestamps exported','sources':{p:hashlib.sha256((SOURCE/p).read_bytes()).hexdigest() for p in ['examples/signal_examples.csv','quality/channel_summary.csv']},'example_checks':metrics,'output_partition':rows,'validation':['example timestamps advance exactly one minute','one segment per displayed channel','residual equals raw minus online trend','strict output absent at provisional samples','strict plus provisional plus no output equals input rows'],'limitations':['unknown channel meaning and unit','different example segments and independent y scales','no clinical accuracy claims','continuous example does not demonstrate missing-gap behavior']}
(OUT/'graph_data.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'graphs':3,'checks':'passed','output':str(OUT)},ensure_ascii=False))
