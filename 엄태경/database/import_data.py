"""원본 보존 테이블을 MariaDB에 입력하고 건수·0·NULL·재입력 안전성을 확인합니다."""
from pathlib import Path
import argparse,os,re,json,datetime,math
import pandas as pd

def safe_database(name):
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,63}',name):
        raise ValueError('DB 이름은 영문으로 시작하는 영문·숫자·밑줄 64자 이내여야 합니다.')
    return name

def schema_for(manifest,database):
    database=safe_database(database)
    parts=[f'CREATE DATABASE IF NOT EXISTS `{database}` CHARACTER SET utf8mb4 COLLATE utf8mb4_bin;',f'USE `{database}`;']
    for item in manifest:
        table=item['table'];safe_database(table)
        numeric=''.join(f'  `{col}` DOUBLE NULL,\n' for col in item['numeric_columns'])
        parts.append(f'''CREATE TABLE IF NOT EXISTS `{table}` (
  row_key CHAR(64) CHARACTER SET ascii NOT NULL PRIMARY KEY,
  source_file VARCHAR(255) NOT NULL,
  source_sheet VARCHAR(64) NOT NULL,
  source_row INT UNSIGNED NOT NULL,
  source_sha256 CHAR(64) CHARACTER SET ascii NOT NULL,
  patient_id_candidate VARCHAR(64) NULL,
  time_local_candidate DATETIME(6) NULL,
  device_id_candidate VARCHAR(128) NULL,
{numeric}  raw_payload LONGTEXT NOT NULL CHECK (JSON_VALID(raw_payload)),
  quality_flags LONGTEXT NOT NULL CHECK (JSON_VALID(quality_flags)),
  interpretation_context LONGTEXT NOT NULL CHECK (JSON_VALID(interpretation_context)),
  utc_from_explicit_time_token DATETIME(6) NULL,
  INDEX idx_patient_time (patient_id_candidate,time_local_candidate),
  INDEX idx_source_version (source_sha256,source_row)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin;''')
    return '\n\n'.join(parts)

def scalar(value):
    if pd.isna(value):return None
    if hasattr(value,'item'):value=value.item()
    if isinstance(value,float) and not math.isfinite(value):return None
    return value

def record_values(record,item):
    dt=record.get('time_local_candidate')
    timestamp=None if pd.isna(dt) else pd.Timestamp(dt).to_pydatetime()
    if timestamp is not None and timestamp.tzinfo is not None:raise ValueError('벽시계 후보는 시간대 없는 값이어야 합니다')
    explicit=record.get('utc_from_explicit_time_token')
    explicit_utc=None if pd.isna(explicit) else pd.Timestamp(explicit).tz_convert('UTC').tz_localize(None).to_pydatetime()
    context={c:scalar(record[c]) for c in item.get('context_columns',[])}
    context['interpretation_version']=item.get('interpretation_version','clarity-v1')
    context['assumption_register_sha256']=item.get('assumption_register_sha256')
    raw={c:str(record[c]) for c in item['raw_columns']}
    flags={c:None if pd.isna(record[c]) else bool(record[c]) for c in item['flag_columns']}
    return [record['row_key'],record['source_file'],record['source_sheet'],int(record['source_row']),record['source_sha256'],scalar(record.get('patient_id_candidate')),timestamp,scalar(record.get('device_id_candidate'))]+[scalar(record[c]) for c in item['numeric_columns']]+[json.dumps(raw,ensure_ascii=False),json.dumps(flags,ensure_ascii=False),json.dumps(context,ensure_ascii=False),explicit_utc]

def sql_and_rows(df,item):
    columns=['row_key','source_file','source_sheet','source_row','source_sha256','patient_id_candidate','time_local_candidate','device_id_candidate']+item['numeric_columns']+['raw_payload','quality_flags','interpretation_context','utc_from_explicit_time_token']
    sql=f"INSERT INTO `{item['table']}` ("+','.join('`'+c+'`' for c in columns)+') VALUES ('+','.join(['%s']*len(columns))+') ON DUPLICATE KEY UPDATE row_key=VALUES(row_key)'
    return sql,[record_values(row,item) for row in df.to_dict('records')]

def run(data_dir,manifest_path,database,dry_run=False):
    database=safe_database(database)
    manifest=json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    ddl=schema_for(manifest,database)
    (Path(manifest_path).parent/'schema.sql').write_text(ddl,encoding='utf-8')
    if dry_run:
        totals=[]
        for item in manifest:
            df=pd.read_parquet(Path(data_dir)/item['file'])
            if len(df)!=item['rows'] or not df.row_key.is_unique:raise ValueError('입력 파일 계약 불일치')
            # 전체 행 직렬화 가능 여부를 확인하되 서버 입력 성공으로 표현하지 않습니다.
            sql,rows=sql_and_rows(df,item)
            if len(rows)!=len(df):raise ValueError('직렬화 행 수 불일치')
            totals.append({'table':item['table'],'rows':len(rows),'dry_run':True})
        return {'status':'dry_run_only','tables':totals}
    import pymysql
    if 'DB_PASSWORD' not in os.environ:raise ValueError('DB_PASSWORD 환경변수를 설정하세요. 비밀번호는 코드에 쓰지 않습니다.')
    conn=pymysql.connect(host=os.environ.get('DB_HOST','127.0.0.1'),port=int(os.environ.get('DB_PORT','3306')),user=os.environ.get('DB_USER','sensor_user'),password=os.environ['DB_PASSWORD'],charset='utf8mb4',autocommit=False,connect_timeout=5,read_timeout=120,write_timeout=120)
    results=[];table_source_versions={}
    try:
        with conn.cursor() as cur:
            cur.execute('SET SESSION sql_mode=%s',('STRICT_ALL_TABLES,NO_ZERO_DATE,NO_ZERO_IN_DATE,ERROR_FOR_DIVISION_BY_ZERO',))
            cur.execute('SET SESSION time_zone=%s',('+00:00',))
            for statement in ddl.split(';'):
                if statement.strip():cur.execute(statement)
            cur.execute('SELECT VERSION()');version=cur.fetchone()[0]
        for item in manifest:
            df=pd.read_parquet(Path(data_dir)/item['file']);sql,rows=sql_and_rows(df,item)
            table_source_versions[item['table']]=sorted(df.source_sha256.unique().tolist())
            with conn.cursor() as cur:
                for start in range(0,len(rows),1000):cur.executemany(sql,rows[start:start+1000])
                # 기존의 다른 데이터와 섞이지 않도록 이번 입력 키로만 검증합니다.
                cur.execute('CREATE TEMPORARY TABLE expected_keys (row_key CHAR(64) CHARACTER SET ascii PRIMARY KEY)')
                cur.executemany('INSERT INTO expected_keys(row_key) VALUES (%s)',[(x[0],) for x in rows])
                cur.execute(f"SELECT COUNT(*) FROM `{item['table']}` t JOIN expected_keys e ON t.row_key=e.row_key")
                loaded=cur.fetchone()[0]
                if loaded!=len(df):raise ValueError('DB入力件数不一致')
                metrics={}
                for col in item['numeric_columns']:
                    cur.execute(f"SELECT SUM(t.`{col}`=0),SUM(t.`{col}` IS NULL) FROM `{item['table']}` t JOIN expected_keys e ON t.row_key=e.row_key")
                    zeros,nulls=cur.fetchone();expected_zero=int(df[col].eq(0).sum());expected_null=int(df[col].isna().sum())
                    if int(zeros or 0)!=expected_zero or int(nulls or 0)!=expected_null:raise ValueError('0/NULL 보존 불일치')
                    metrics[col]={'zero':int(zeros or 0),'null':int(nulls or 0)}
                cur.execute(f"SELECT t.row_key,t.raw_payload FROM `{item['table']}` t JOIN expected_keys e ON t.row_key=e.row_key ORDER BY t.row_key LIMIT 3")
                source=df.set_index('row_key')
                for key,payload in cur.fetchall():
                    if json.loads(payload)!={c:str(source.loc[key,c]) for c in item['raw_columns']}:raise ValueError('원문 보존 불일치')
                # 같은 파일 재입력으로 건수가 늘지 않는지 확인합니다.
                for start in range(0,len(rows),1000):cur.executemany(sql,rows[start:start+1000])
                cur.execute(f"SELECT COUNT(*) FROM `{item['table']}` t JOIN expected_keys e ON t.row_key=e.row_key")
                if cur.fetchone()[0]!=loaded:raise ValueError('재입력으로 건수가 증가했습니다')
                cur.execute('DROP TEMPORARY TABLE expected_keys')
            conn.commit()
            results.append({'table':item['table'],'expected_rows':len(df),'loaded_rows':loaded,'reimport_idempotent':True,'raw_sample_roundtrip':True,'numeric_metrics':metrics})
            print(item['table'],loaded,'rows verified',flush=True)
        with conn.cursor() as cur:
            cur.execute('SELECT COUNT(*),COUNT(DISTINCT patient_id_candidate),MIN(time_local_candidate),MAX(time_local_candidate) FROM gateway')
            count,patients,start,end=cur.fetchone()
            query_summary={'gateway_rows':count,'gateway_patients':patients,'first_local_candidate':str(start),'last_local_candidate':str(end)}
        return {'status':'actual_mariadb_verified','server_version':version,'database':database,'table_source_versions':table_source_versions,'tables':results,'query_summary':query_summary,'secrets_included':False,'interpretation_version':'clarity-v1','semantic_confirmation':False}
    except Exception:
        conn.rollback();raise
    finally:conn.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,default=Path(__file__).with_name('import_manifest.json'))
    parser.add_argument('--database',default=os.environ.get('DB_NAME','sensor_week1_clarity'))
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--report',type=Path,default=Path(__file__).with_name('db_validation.json'))
    args=parser.parse_args()
    result=run(args.data_dir,args.manifest,args.database,args.dry_run)
    args.report.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(result['status'])
