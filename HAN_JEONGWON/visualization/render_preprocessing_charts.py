from pathlib import Path
import argparse,json,hashlib
import pandas as pd
from reportlab.graphics.shapes import Drawing,Rect,Line,String
from reportlab.graphics import renderSVG,renderPDF
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

p=argparse.ArgumentParser(description='Render aggregate preprocessing charts without patient records.')
p.add_argument('--source-dir',required=True,help='Directory containing sensor_row_processing.csv and data_quality_indicators.csv')
p.add_argument('--output-dir',required=True)
p.add_argument('--font-path',default='C:/Windows/Fonts/malgun.ttf')
a=p.parse_args();source=Path(a.source_dir);out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
pdfmetrics.registerFont(TTFont('Korean',a.font_path))
palette={'ink':'#17293C','muted':'#596879','grid':'#DFE5EC','raw':'#8793A3','clean':'#225F99','duplicate':'#B47A21','conflict':'#AB5D46','background':'#EEF2F6'}
def col(s):return HexColor(palette.get(s,s))
def text(d,x,y,t,size=17,c='ink',anchor='start'):d.add(String(x,y,str(t),fontName='Korean',fontSize=size,fillColor=col(c),textAnchor=anchor))
def rect(d,x,y,w,h,c):d.add(Rect(x,y,w,h,fillColor=col(c),strokeColor=None))
def line(d,x,y,xx,yy,c='grid'):d.add(Line(x,y,xx,yy,strokeColor=col(c),strokeWidth=1))
def new(h,title,sub):
 d=Drawing(1440,h);rect(d,0,0,1440,h,'#FFFFFF');text(d,42,h-49,title,28);text(d,42,h-86,sub,17,'muted');return d
def save(d,name,label):
 file=out/(name+'.svg');renderSVG.drawToFile(d,str(file));s=file.read_text(encoding='utf-8').replace('font-family: Korean;','font-family: Malgun Gothic, Apple SD Gothic Neo, Noto Sans KR, sans-serif;').replace('<svg ','<svg role="img" aria-label="'+label+'" ',1)
 file.write_text(s,encoding='utf-8');renderPDF.drawToFile(d,str(out/(name+'.pdf')))
rows=pd.read_csv(source/'sensor_row_processing.csv');quality=pd.read_csv(source/'data_quality_indicators.csv')
for r in rows.itertuples():
 assert r.parsed_rows==r.clean_rows+r.equivalent_duplicate_rows_excluded+r.conflicting_rows_quarantined
 assert abs(r.clean_retention_rate-r.clean_rows/r.parsed_rows)<1e-12
for r in quality.itertuples():assert 0<=r.count<=r.denominator and abs(r.rate-r.count/r.denominator)<1e-12

d=new(1030,'센서 기록 정제 전후: 남긴 기록과 제외·격리한 기록','상단은 읽은 행과 정제 후 행을 같은 축으로 비교 · 하단은 제외·격리 건수만 확대 · 두 영역의 축 범위가 다름')
text(d,42,894,'1. 읽은 기록 → 분석용 정제 기록',21)
for x,label,c in [(850,'읽은 행','raw'),(1090,'정제 후','clean')]:rect(d,x,891,26,16,c);text(d,x+37,890,label)
left,width=220,1030
for tick in [0,50000,100000,150000,200000]:
 x=left+width*tick/200000;line(d,x,545,x,852);text(d,x,519,f'{tick:,}',15,'muted','middle')
for i,r in enumerate(rows.itertuples()):
 y=770-i*154;text(d,185,y+27,r.dataset,21,'ink','end')
 for yy,value,c,label in [(y+28,r.parsed_rows,'raw','읽은 행'),(y-19,r.clean_rows,'clean','정제 후')]:
  ww=width*value/200000;rect(d,left,yy,ww,32,c);text(d,left+ww-12,yy+9,f'{label} {value:,}',17,'#FFFFFF','end')
 text(d,left,y-50,f'보존 {r.clean_retention_rate:.2%}  ·  제외·격리 합계 {r.parsed_rows-r.clean_rows:,}행',17,'muted')
text(d,1250,487,'단위: 행',15,'muted','end')
text(d,42,440,'2. 제외·격리 내역 확대',21)
for x,label,c in [(760,'동등 중복 초과 행 제외','duplicate'),(1115,'충돌 행 격리','conflict')]:rect(d,x,437,22,16,c);text(d,x+33,436,label,17)
for tick in [0,1000,2000,3000,4000]:
 x=left+width*tick/4000;line(d,x,165,x,402);text(d,x,140,f'{tick:,}',15,'muted','middle')
for i,r in enumerate(rows.itertuples()):
 y=338-i*116;text(d,185,y+11,r.dataset,20,'ink','end')
 for yy,value,c in [(y+17,r.equivalent_duplicate_rows_excluded,'duplicate'),(y-25,r.conflicting_rows_quarantined,'conflict')]:
  ww=width*value/4000;rect(d,left,yy,ww,28,c);text(d,left+ww+13,yy+6,f'{value:,}행 ({value/r.parsed_rows:.2%})',17)
text(d,42,89,'비율 분모는 센서별 읽은 행 수입니다. 읽은 행 = 정제 후 + 동등 중복 제외 + 충돌 격리입니다.',17)
text(d,42,52,'중복은 동일값의 초과 행만 제외했습니다. 충돌은 어느 값이 맞는지 알 수 없어 해당 센서·시각의 기록을 격리했습니다.',16,'muted')
save(d,'04_preprocessing_before_after','센서별 읽은 행과 정제 후 행, 중복 제외 및 충돌 격리의 건수와 비율')

d=new(850,'정제 후에도 남겨 둔 결측·미확정 정보','품질 현황을 표시한 그래프 · 결측·미매핑을 실제 임상 이상으로 확정하지 않음 · 항목이 겹칠 수 있어 합산하지 않음')
meta={'motion_movement_missing':('motion / 움직임지수 결측','빈칸 유지 · 실제 0과 구분 · 원시 값 보간 없음','clean'),
'motion_posture_unmapped':('motion / 자세 코드 미매핑','원문 유지 · 임의 자세 변환 없음 · 기업 코드 정의 확인','duplicate'),
'gateway_reported_unit_missing':('gateway / 보고 단위 결측','단위 누락 표시 · 채널 의미와 단위의 공식 확인 필요','conflict')}
left,width=95,1250
for i,r in enumerate(quality.itertuples()):
 label,action,c=meta[r.indicator];y=612-i*174
 text(d,left,y+54,label,21);text(d,left+width,y+54,f'{r.count:,} / {r.denominator:,}행 = {r.rate:.2%}',19,'ink','end')
 rect(d,left,y,width,34,'background');rect(d,left,y,width*r.rate,34,c)
 text(d,left,y-33,action,17,'muted')
for tick in [0,25,50,75,100]:text(d,left+width*tick/100,190,str(tick)+'%',15,'muted','middle')
text(d,42,132,'분모: motion 항목은 정제 motion 전체 178,494행, gateway 항목은 정제 gateway 전체 178,203행입니다.',17)
text(d,42,91,'배경 영역은 해당 표시가 없는 행을 뜻합니다. 나머지 항목까지 정상·확정되었다는 의미는 아닙니다.',16,'muted')
text(d,42,50,'전처리는 불확실성을 없앤 것으로 꾸미지 않고, 이후 분석에서 구분할 수 있도록 표시를 보존했습니다.',17)
save(d,'05_quality_context','정제 데이터의 결측과 미매핑 비율, 분모 및 각 항목의 처리 방침')
proof={'scope':'Aggregate preprocessing charts only; no patient identifiers exported','sources':{n:hashlib.sha256((source/n).read_bytes()).hexdigest() for n in ['sensor_row_processing.csv','data_quality_indicators.csv']},'row_processing':rows.to_dict(orient='records'),'quality_indicators':quality.to_dict(orient='records'),'checks':['parsed = clean + excluded duplicates + quarantined conflicts','retention rate recomputed','quality rates recomputed with sensor-specific denominators'],'limits':['not clinical accuracy or model performance','quality indicators can overlap','upper and lower count scales differ','remaining quality rows are not necessarily normal']}
(out/'preprocessing_chart_data.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print('Created 2 charts; arithmetic and denominator checks passed.')
