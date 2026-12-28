from agi_core.tool_firewall import ToolFirewall, ToolPolicy

def fw():
    return ToolFirewall([ToolPolicy("search", "read"), ToolPolicy("send_email", "external", requires_approval=True),
                         ToolPolicy("delete", "destructive")], max_risk="external")

def test_allowlist_and_risk():
    f = fw(); assert f.check("search", {"q": "x"}).allowed
    assert not f.check("unknown").allowed
    assert not f.check("delete").allowed

def test_approval_gate():
    f = fw(); d = f.check("send_email", {"to": "a@b.c"})
    assert not d.allowed and d.requires_approval
    assert f.check("send_email", {"to": "a@b.c"}, approved=True).allowed

def test_budgets_and_args():
    f = ToolFirewall([ToolPolicy("search", "read", max_calls=1, allowed_arg_keys={"q"})])
    assert f.check("search", {"q": "x"}).allowed
    assert not f.check("search", {"q": "y"}).allowed
    f2 = ToolFirewall([ToolPolicy("search", "read", allowed_arg_keys={"q"})])
    assert not f2.check("search", {"evil": "x"}).allowed
