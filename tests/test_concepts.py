from agi_core.concepts import PrototypeClassifier, ExemplarClassifier

def test_few_shot_concepts():
    for clf in (PrototypeClassifier(), ExemplarClassifier()):
        clf.learn("cat",[1.0,0.0]); clf.learn("dog",[0.0,1.0])
        assert clf.classify([0.9,0.1])=="cat"
        assert clf.classify([0.1,0.9])=="dog"
