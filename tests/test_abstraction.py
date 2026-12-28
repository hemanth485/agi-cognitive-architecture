from agi_core.abstraction import solve_by_program_search, make_task, rotate90

def test_program_search_single():
    demos=make_task("rotate90",[[[1,2],[3,4]],[[0,1,2],[3,4,5]]])
    program,out=solve_by_program_search(demos,[[1,0],[0,0]])
    assert program==["rotate90"] and out==rotate90([[1,0],[0,0]])

def test_program_search_composed():
    g=[[1,2],[3,4]]
    demos=[(g,rotate90([[2,1],[4,3]]))]  # flip_h then rotate90
    program,out=solve_by_program_search(demos,g,max_depth=2)
    assert program is not None and out==demos[0][1]

def test_program_search_unsolvable():
    demos=[([[1]],[[2]])]
    program,out=solve_by_program_search(demos,[[1]],max_depth=1)
    assert program is None
