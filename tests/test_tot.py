from agi_core.planning_search import TreeOfThoughts

def test_tree_of_thoughts_finds_best_branch():
    children={"start":["bad","good"],"bad":["bad-end"],"good":["great-end"]}
    scores={"start":0,"bad":0.1,"good":0.8,"bad-end":0.2,"great-end":1.0}
    tot=TreeOfThoughts(lambda t,d:children.get(t,[]),lambda t:scores[t],
                       beam_width=2,max_depth=2)
    out=tot.search("start")
    assert out["best_path"]==["start","good","great-end"]
    assert out["best_score"]==1.0
