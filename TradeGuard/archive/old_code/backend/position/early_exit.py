def detect(position,exit_score,thesis_state,structural_exit,coverage,config,full_exit):
    if not full_exit:return 'NONE'
    if position.current_R is None or exit_score is None or thesis_state=='UNAVAILABLE' or coverage<config.min_evidence_coverage:return 'UNAVAILABLE'
    if position.current_R>0 and thesis_state=='THESIS_VALID' and not structural_exit and exit_score<config.early_exit_max_score:return 'HIGH'
    return 'NONE'
