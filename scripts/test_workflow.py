"""Offline checks for intake, singer routing, matching and editable alignment."""
import tempfile,unittest
from pathlib import Path
from anchors import match
from perform import select,plan
from score import parse,align
from sources import lrc,save
from lyrics_mv import group,active_rows

class WorkflowTests(unittest.TestCase):
    def test_lyrics(self):
        lines=lrc('[offset:+200]\n[00:09.00][00:01.50]词')
        self.assertEqual([r['start'] for r in lines],[1.7,9.2])
        with self.assertRaises(ValueError):
            parse('等你[乙]回来',['甲','乙'])
        parsed=parse('[甲]等你[乙]回来（来字轻颤）\n[合唱]回来',['甲','乙'])
        events=parsed['lines'][0]['events']
        self.assertEqual([e['singers'] for e in events],[['甲'],['甲'],['乙'],['乙']])
        self.assertEqual(parsed['lines'][1]['events'][0]['singers'],['甲','乙'])
        self.assertEqual(parsed['commands'][0]['after'],4)
        self.assertEqual(parsed['lines'][0]['text'],'等你回来')

    def test_alignment(self):
        rows=[dict(char=ch,start=a,end=b,accent=ch=='来') for ch,a,b in
              zip('等你回来',[0,.6,.8,1.1],[.6,.8,1.1,1.9])]
        def mapping(txt):
            return align(rows,parse(txt,['v'])['lines'][0]['events'])
        self.assertEqual(mapping('等着你回来')[0],(0,1,2))
        self.assertEqual(mapping('等你来')[-1],(3,1,1))
        with self.assertRaises(ValueError):
            mapping('我一直在这里等你回来')
        groups,issues=match([dict(text='等你回来')],rows[:1]+rows[2:])
        self.assertEqual(len(issues),1)
        self.assertIsNone(groups[0][1]['start'])

    def test_source_priority(self):
        rows=[dict(char='你',kind='tts'),dict(char='拟'),dict(char='你')]
        for i,label in enumerate(['tts','homophone','exact']):
            self.assertEqual(select(rows[:i+1],dict(char='你'))['match'],label)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            save(p/'bank.json',[dict(char='你',path=__file__)])
            score=dict(cast=['甲','乙'],duration=1,commands=[],events=[
                dict(start=0,end=1,line=1,index=1,char='你',singers=['乙'])])
            runs,missing=plan(score,{'甲':{'banks':[p/'bank.json']},'乙':{}},p)
            self.assertFalse(runs)
            self.assertEqual(missing['乙'][0]['text'],'你')
            score['commands']=[{'id':1}]
            with self.assertRaises(ValueError):
                plan(score,{},p)

    def test_original_clock(self):
        lines=group(dict(events=[dict(line=i,start=i,end=i+1) for i in (1,2,3)]))
        self.assertEqual([idx for idx,row in active_rows(lines,1.4)],[0,1])
        self.assertEqual([idx for idx,row in active_rows(lines,2.4)],[1,2])
        self.assertEqual(active_rows(lines,4.3),[])
if __name__=='__main__':
    unittest.main()
