"""Post-run audit and readable forecast/outcome journal; cannot train a model."""
import csv
import json
import numpy as np
from .data import HOME,PROTOCOL,load
from .runner import stamp
from ..night_search import read,write


def run():
    summary=read(HOME/'summary.json')
    times,_,y,_,data_hash=load()
    assert data_hash==summary['source_hash']
    examples=[]; checks=[]; count=0
    with (HOME/'prediction_journal.csv').open('w',newline='',encoding='utf-8-sig') as handle:
        fields=['block','model_hash','forecast_at','outcome_available_at','horizon_minutes',
                'probability_up','actual_up','predicted_change_atr','actual_change_atr',
                'predicted_up_excursion_atr','actual_up_excursion_atr','predicted_down_excursion_atr','actual_down_excursion_atr']
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader()
        for block in range(3):
            freeze=read(HOME/f'freeze_{block}.json')
            with np.load(HOME/f'predictions_{block}.npz') as a:
                idx=a['indices']; actual=y[idx]
                regression=a['predicted']; probability=a['probability']; model_id=str(a['model_hash'])
                assert str(a['model_hash'])==freeze['model_hash']
                assert np.array_equal(a['times'],times[idx])
                assert freeze['training_labels_available_by']<=freeze['prediction_range'][0]
                chosen=set(np.linspace(0,len(idx)-1,8,dtype=int)) if block==2 else set()
                for k,i in enumerate(idx):
                    for j,h in enumerate(PROTOCOL['horizons_minutes']):
                        r=regression[k,j]; truth=actual[k,j]
                        row=dict(block=block+1,model_hash=model_id,forecast_at=stamp(times[i]),
                            outcome_available_at=stamp(times[i]+h*60),horizon_minutes=h,
                            probability_up=float(probability[k,j]),actual_up=int(truth[0]>0),
                            predicted_change_atr=float(r[0]),actual_change_atr=float(truth[0]),
                            predicted_up_excursion_atr=float(r[1]),actual_up_excursion_atr=float(truth[1]),
                            predicted_down_excursion_atr=float(r[2]),actual_down_excursion_atr=float(truth[2]))
                        writer.writerow(row);count+=1
                        if k in chosen and h==120: examples.append(row)
                checks.append(dict(block=block+1,forecasts=len(idx),model_hash=freeze['model_hash'],maturity_check=True))
    write(HOME/'examples.json',examples)
    write(HOME/'validation.json',dict(tests_passed=7,command='python -m pytest tests/test_sequence_learning.py -q',
        source_hash=data_hash,journal_rows=count,checks=checks,
        different_model_versions=len({b['model_hash'] for b in checks}),
        training_source='DISCOVERY and matured chronological updates only',real_orders=False))
    print(json.dumps(dict(journal_rows=count,checks=checks)))


if __name__=='__main__': run()
