import time
from agi_core.memory_stream import MemoryStream, TieredMemory

def test_retrieval_prefers_relevant_important():
    ms=MemoryStream()
    ms.add("tidied the room",importance=2)
    ms.add("asked crush on a date at the park",importance=9)
    ms.add("bought groceries",importance=3)
    top=ms.retrieve("date park",k=1)
    assert "date" in top[0].text

def test_reflection_trigger():
    ms=MemoryStream(reflection_threshold=15)
    ms.add("big event one",importance=8); ms.add("big event two",importance=8)
    assert ms.should_reflect()
    rec=ms.reflect(); assert rec.kind=="reflection" and not ms.should_reflect()

def test_tiered_memory_paging():
    tm=TieredMemory(working_budget=50)
    tm.append_working("x"*40); paged=tm.append_working("y"*40)
    assert paged>=1 and tm.working_size<=50 and tm.recall
    tm.archive("fact","Bengaluru is home")
    assert tm.retrieve_archival("fact")=="Bengaluru is home"
    tm.append_working("remember the marathon medal")
    for _ in range(5): tm.append_working("z"*40)
    assert tm.search_recall("marathon medal")
