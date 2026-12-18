import unittest

import torch

from src.calibrate_thresholds import summarize
from src.data import TYPES
from src.pipeline import merge_predictions


class ThresholdTests(unittest.TestCase):
    def test_class_thresholds_preserve_exact_span_positions(self):
        class Model:
            def eval(self):return self
            def __call__(self,ids,mask,offsets):
                x=torch.full((1,len(TYPES),4,4),-1e12)
                x[0,0,1,2]=.1;x[0,1,1,1]=-.3
                return x
        data=[{"input_ids":torch.tensor([0,1,2,0]),"attention_mask":torch.tensor([1,1,1,1]),
               "offsets":torch.tensor([(0,0),(0,1),(1,2),(0,0)]),"spans":[],"source_row":0,"base":0}]
        originals=[{"text":"腹痛"}]
        self.assertEqual(merge_predictions(Model(),data,originals,1,"cpu"),[[('dis',0,1)]])
        self.assertEqual(merge_predictions(Model(),data,originals,1,"cpu",{"dis":.2,"sym":-.5}),[[('sym',0,0)]])

    def test_calibration_does_not_select_using_evaluation_rows(self):
        records=[{"text":"腹痛","entities":[{"type":"sym","start_idx":0,"end_idx":1,"entity":"腹痛"}]} for _ in range(8)]
        scores=[[('sym',0,1,-.2)] for _ in records]
        a=summarize(records,scores,seed=3)
        changed=[list(s) for s in scores]
        for row in a['evaluation_rows']:changed[row]=[]
        b=summarize(records,changed,seed=3)
        self.assertEqual(a['thresholds'],b['thresholds'])


if __name__=="__main__":unittest.main()
