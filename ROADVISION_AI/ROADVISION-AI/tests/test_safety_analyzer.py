import unittest
from types import SimpleNamespace
from backend.ai.safety_analyzer import SafetyAnalyzer

class Boxes(SimpleNamespace):
    def __len__(self): return len(self.xyxy.v)

class Tensor:
    def __init__(self, v): self.v=v
    def cpu(self): return self
    def tolist(self): return self.v
    def int(self): return self

def boxes(items):
    xyxy=[]; ids=[]; classes=[]
    for tid,cid,cx,cy in items:
        xyxy.append([cx-5,cy-5,cx+5,cy+5]); ids.append(tid); classes.append(cid)
    return Boxes(xyxy=Tensor(xyxy),id=Tensor(ids),cls=Tensor(classes))

class Tests(unittest.TestCase):
    names={0:"person",2:"car"}
    def test_zone_is_info(self):
        a=SafetyAnalyzer(zone=(0,0,1,1))
        e=a.update(1,boxes([(1,2,50,50)]),self.names,100,100)
        self.assertEqual(e[0]["event_type"],"ZONE_ENTRY_INFO")
        self.assertEqual(e[0]["severity"],"INFO")
    def test_proximity_persistent_and_deduplicated(self):
        a=SafetyAnalyzer(zone=(0,0,1,1),proximity_pixels=70,proximity_min_frames=3)
        events=[]
        for f in range(1,9):
            events += a.update(f,boxes([(1,0,40,40),(2,2,70,40)]),self.names,200,100)
        warnings=[e for e in events if e["event_type"]=="PERSISTENT_PROXIMITY_REVIEW"]
        self.assertEqual(len(warnings),1)
    def test_wrong_way_disabled_by_default(self):
        a=SafetyAnalyzer(zone=(0,0,1,1))
        e=a.update(1,boxes([(1,2,50,50)]),self.names,100,100)
        self.assertFalse(any("DIRECTION" in x["event_type"] for x in e))
    def test_bad_zone_rejected(self):
        with self.assertRaises(ValueError): SafetyAnalyzer(zone=(.8,.2,.1,.9))

if __name__=="__main__": unittest.main()
