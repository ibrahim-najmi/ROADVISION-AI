import unittest
from types import SimpleNamespace
from backend.ai.traffic_analytics import TrafficAnalytics
class Tensor:
    def __init__(self,v): self.v=v
    def cpu(self): return self
    def tolist(self): return self.v
    def int(self): return self
class Boxes(SimpleNamespace):
    def __len__(self): return len(self.xyxy.v)
def make(items):
    xy=[]; ids=[]; cls=[]
    for tid,cid,cx,cy in items: xy.append([cx-4,cy-4,cx+4,cy+4]); ids.append(tid); cls.append(cid)
    return Boxes(xyxy=Tensor(xy),id=Tensor(ids),cls=Tensor(cls))
class TrafficTests(unittest.TestCase):
    def test_pedestrian_is_not_vehicle_crossing(self):
        a=TrafficAnalytics(50); names={0:'person',2:'car'}
        a.update_frame(1,make([(1,0,20,40),(2,2,40,40)]),names)
        events,_,_=a.update_frame(2,make([(1,0,20,60),(2,2,40,60)]),names)
        self.assertEqual(len(events),1); self.assertEqual(events[0]['class'],'car')
    def test_vehicle_crossing_counted_once(self):
        a=TrafficAnalytics(50); names={2:'car'}
        a.update_frame(1,make([(7,2,20,40)]),names)
        a.update_frame(2,make([(7,2,20,60)]),names)
        a.update_frame(3,make([(7,2,20,70)]),names)
        self.assertEqual(len(a.events),1)
if __name__=='__main__': unittest.main()
