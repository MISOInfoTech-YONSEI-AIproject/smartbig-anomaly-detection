import unittest,importlib.util,json,ast
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('clarity_db',ROOT/'database/import_data.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
class ClarityContract(unittest.TestCase):
 def record(self):
  return {'row_key':'a'*64,'source_file':'test.csv','source_sheet':'','source_row':2,'source_sha256':'b'*64,'patient_id_candidate':'P00001','time_local_candidate':pd.Timestamp('2026-06-01 09:00:00'),'utc_from_explicit_time_token':pd.NaT,'c05_numeric':0.0,'raw_c05':' 0.000 ','time_zone_evidence':'not_stated'}
 def item(self):return {'raw_columns':['raw_c05'],'numeric_columns':['c05_numeric'],'flag_columns':[],'context_columns':['time_zone_evidence']}
 def test_no_implicit_utc_shift(self):
  row=module.record_values(self.record(),self.item());self.assertEqual(str(row[6]),'2026-06-01 09:00:00');self.assertIsNone(row[-1])
 def test_explicit_utc_kept_separate(self):
  r=self.record();r['utc_from_explicit_time_token']=pd.Timestamp('2026-06-01 00:00:00',tz='UTC')
  row=module.record_values(r,self.item());self.assertEqual(str(row[-1]),'2026-06-01 00:00:00');self.assertEqual(str(row[6]),'2026-06-01 09:00:00')
 def test_aware_local_candidate_rejected(self):
  r=self.record();r['time_local_candidate']=pd.Timestamp('2026-06-01 09:00:00',tz='Asia/Seoul')
  with self.assertRaises(ValueError):module.record_values(r,self.item())
 def test_raw_zero_and_context_preserved(self):
  row=module.record_values(self.record(),self.item());self.assertEqual(row[8],0);self.assertEqual(json.loads(row[9])['raw_c05'],' 0.000 ');self.assertEqual(json.loads(row[11])['time_zone_evidence'],'not_stated')
 def test_schema_context_and_neutral_names(self):
  s=module.schema_for([{'table':'gateway','numeric_columns':['c05_numeric']}],'clarity_test')
  self.assertIn('interpretation_context',s);self.assertIn('time_local_candidate',s);self.assertNotIn('event_at_utc',s);self.assertNotIn('DROP ',s.upper())
 def test_database_identifier_guard(self):
  with self.assertRaises(ValueError):module.safe_database('x;DROP DATABASE y')
if __name__=='__main__':unittest.main()
