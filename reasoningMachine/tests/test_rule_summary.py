"""Exercise semantic export, not just the command-line help path."""
import json
import torch
import pytest
from part5_exp.rule_audit.refit_rules import summarize


def test_summary_end_to_end(tmp_path):
    pruning=tmp_path/'pruned';pruning.mkdir()
    checkpoint=tmp_path/'model.pt'
    torch.save({'feature_map':[31]*9+[7], 'directions':[1,-1]+[1]*8,
                'config':{'tau_min':.05,'tau_max':5.}}, checkpoint)
    text='Rule 0\n P0(+)\nRule 1\n P1(+)\nRule 2\n P0(-)\nRule 3\n P1(-)\nRule 4\n P9(+)\nRule 5\n'
    for name in ['rules_all.txt','rules_pruned.txt']:(pruning/name).write_text(text)
    (pruning/'pruning_stats.json').write_text(json.dumps({'R_initial':6,'R_final':6,'final_active_indices':list(range(6))}))
    state={}
    for i in range(10):
        state[f'predicates.predicates.{i}.c0']=torch.tensor(.5)
        state[f'predicates.predicates.{i}.tau_raw']=torch.tensor(0.)
    torch.save({'model_state_dict':state},pruning/'pruned_calibrated.pt')
    output=tmp_path/'summary.json';summarize(pruning,checkpoint,output)
    d=json.loads(output.read_text())
    assert d['n_nonempty_rules']==5
    assert d['n_action_bearing_rules']==4
    assert d['n_state_only_rules']==1
    assert d['semantic_motif_counts']['Toward bean']==2
    meanings=[r['predicate_details'][0]['meaning'] for r in d['rules'][:4]]
    assert meanings==['take a shortest path toward a bean','avoid a shortest path toward a bean',
                      'avoid a shortest path toward a bean','take a shortest path toward a bean']
    assert (tmp_path/'rules_pruned_corrected.txt').is_file()
    with pytest.raises(FileExistsError):summarize(pruning,checkpoint,output)
    summarize(pruning,checkpoint,output,refresh_summary=True)
