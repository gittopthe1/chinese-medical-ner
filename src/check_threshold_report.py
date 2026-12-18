"""Recompute selection and aggregate metrics from bundled anonymous count arrays."""
import json
from pathlib import Path

import numpy as np

from .calibrate_thresholds import metric


def main():
    root=Path('reports/ner_threshold_calibration')
    summary=json.loads(root.with_suffix('.json').read_text(encoding='utf-8'))
    with np.load(root.with_suffix('.npz'),allow_pickle=False) as saved:
        counts=saved['counts'];grid=saved['grid'].tolist();types=saved['types'].tolist()
    calibration=np.asarray(summary['calibration_rows']);evaluation=np.asarray(summary['evaluation_rows'])
    assert set(calibration).isdisjoint(set(evaluation)) and len(calibration)+len(evaluation)==len(counts)
    chosen={t:0. for t in types}
    for k,t in enumerate(types):
        if t in ('sym','ite','dep'):
            candidates=[{'threshold':v,**metric(*counts[calibration,k,j].sum(axis=0))} for j,v in enumerate(grid)]
            chosen[t]=max(candidates,key=lambda x:(x['f1'],-abs(x['threshold'])))['threshold']
    assert chosen==summary['thresholds']
    for name,rows,settings in [('calibration_baseline',calibration,{}),('calibration_selected',calibration,chosen),
                               ('evaluation_baseline',evaluation,{}),('evaluation_selected',evaluation,chosen)]:
        totals=np.zeros(3,dtype=np.int64)
        for k,t in enumerate(types):
            values=counts[rows,k,grid.index(settings.get(t,0.))].sum(axis=0)
            actual=metric(*values);expected=summary[name]['per_type'][t]
            assert actual==expected,(name,t)
            totals+=values
        assert metric(*totals)==summary[name]['micro'],name
    print('阈值选择、两部分的逐类/总体整数计数与指标均与报告一致；未加载神经模型。')


if __name__=='__main__':main()
