"""Boundary checks on invented text only. No weights or submission files."""
from unittest import TestCase
from scripts import evidence33_policy as p, evidence33_bench as b


def links(*items):
    return dict(types={}, links=[dict(point=i,statement=k,stance=s,ids=[a]) for i,k,s,a in items], unresolved=[])


def point(n=1):
    return {'kind':'specific', 'reject':[n], 'assert':[2], 'use':[3], 'context':[4]}


class Evidence(TestCase):
    def test_exclude_target_fold(self):
        from scripts.calibrate_evidence33 import fit
        shared = [(i, [1., label], label) for i in range(1,5) for label in (0,1)]
        first = fit(shared+[(0,[1.,0.],0)],0,2)
        second = fit(shared+[(0,[1.,0.],1)],0,2)
        self.assertEqual(first,second)

    def test_selector_ceiling(self):
        from scripts.audit_evidence33 import bounds
        def answer(*ids):
            return dict(location_status='located',effective_decision=dict(
                disposition='same_root',root_ids=list(ids)))
        # One reader got each pair right, but neither reader got the whole set.
        ref = {'x':answer('a','b'),'y':answer('c')}
        a = {'x':answer('a'),'y':answer()}
        b = {'x':answer('b'),'y':answer()}
        d = bounds(ref,[a,b],dict(x=['a','b'],y=[]))
        self.assertEqual(d['exact_if_selecting_diagnosis'],0)
        self.assertEqual(d['exact_if_selecting_each_pair'],1)
        self.assertEqual(d['perfect_proposal_filter'],1)
        self.assertEqual(d['all_wrong_diagnoses']['missing_proposal'],1)

    def test_path_choice(self):
        from scripts.run_evidence33_paths import menu, validate, decide
        route = b.path_terms(['-1','+2'],2)
        item = dict(routes=[route],atoms=['x','y'])
        self.assertEqual(menu(item, [], 0), ({},{}))
        self.assertEqual(menu(item, [dict(point(),use=[2])], 0), ({},{}))
        # Two incomplete points cannot be combined.
        self.assertEqual(menu(item, [dict(point(),reject=[]),dict(point(),use=[2])],0), ({},{}))
        _, decoder = menu(item, [point()], 0)
        self.assertEqual(decoder['P1']['evidence'],{'assert':[2],'reject':[1]})
        valid = {'choice':'P1'}
        self.assertRaises(ValueError,validate,{'P1'},dict(choice='P2'))
        self.assertRaises(ValueError,validate,{'P1'},dict(choice=['P1']))
        data = dict(decoder=decoder,response='a')
        for v,expected in [('clear','credit'),('conflict','reject'),('unclear','unclear')]:
            self.assertEqual(decide(data,dict(status=v),dict(a=valid))['decision'],expected)
        self.assertEqual(decide(data,dict(status='clear'),dict(a={}))['decision'],'failure')
        self.assertEqual(decide(dict(response=None,decoder={}),dict(status='clear'),{})['decision'],'reject')

    def test_complement(self):
        from scripts.evidence33_complement import combine
        yes = dict(decision='credit',veto='clear')
        no = dict(decision='reject',veto='clear')
        self.assertEqual(combine(False,yes,yes),'credit')
        self.assertEqual(combine(True,no,yes),'credit')
        self.assertEqual(combine(False,no,yes),'reject')
        self.assertEqual(combine(True,no,no),'reject')
        self.assertEqual(combine(True,yes,dict(decision='failure')),'failure')
        self.assertEqual(combine(True,dict(decision='unclear'),yes),'unclear')
        conflict = dict(decision='reject',veto='conflict')
        self.assertEqual(combine(True,conflict,conflict),'reject')
        self.assertRaises(ValueError,combine,True,yes,conflict)

    def test_response_encoding(self):
        from scripts import run_evidence33_ids as v2
        table={'S2':'example'}
        tickets=v2.ticket_table([point()])
        self.assertEqual(tickets,{'T1':[1,'reject',1],'T2':[1,'assert',2]})
        self.assertEqual(v2.interpret(4,[point()],table,tickets,{"links":[["S2",["T2"]]]}),
                         links((1,'S2','assert',2)))
        self.assertRaises(ValueError,v2.interpret,4,[point()],table,tickets,{"links":[["S2",["T3"]]]})
        self.assertRaises(ValueError,v2.interpret,4,[point()],table,tickets,{"links":[["S2",["T2","T1"]]]})
        item={"arguments":[{"kind":"specific","links":[["S2","assert",[2]]]}]}
        self.assertEqual(v2.interpret(4,None,table,{},item),
                         dict(links((1,'S2','assert',2)),types={'1':'specific'}))
        self.assertEqual(v2.interpret(4,None,table,{},{"arguments":[]}),links())

    def test_no_loss(self):
        msg=r'If \(x=y, z\), no. But assume $a, b$ and “the claim”.'
        seg=p.fragments(msg)
        self.assertEqual(''.join(t for i,t in seg),msg)
        self.assertIn(r'\(x=y, z\)',dict(seg).values())
        self.assertIn('$a, b$',dict(seg).values())
        self.assertEqual([i for i,_ in seg],list(range(1,len(seg)+1)))

    def test_no_rewrite(self):
        seg=p.fragments('First; second; third; fourth; omitted')
        self.assertNotIn(5,dict(p.display(seg,[point()])['arguments'][0]['segments']))
        self.assertEqual(p.display(seg,None)['segments'],seg)

    def test_veto(self):
        for why in ['absent','present','unclear']:
            self.assertEqual(p.verdict(why,'conflict'),'reject')
        self.assertEqual(p.verdict('absent','clear'),'reject')
        self.assertEqual(p.verdict('present','unclear'),'unclear')
        self.assertEqual(p.verdict('present','clear'),'credit')
        self.assertEqual(p.verdict('absent','unclear'),'reject')
        self.assertRaises(ValueError,p.validate_veto,3,dict(status='conflict',ids=[]))
        self.assertRaises(ValueError,p.validate_veto,3,dict(status='clear',ids=[1]))

    def test_grounding(self):
        for i in [2,3,4,0,True,5]:
            self.assertRaises(ValueError,p.validate_match,4,[point()],['X'],links((1,'X','reject',i)))
        self.assertRaises(ValueError,p.validate_match,4,[point(3)],['X'],links((1,'X','reject',3)))
        self.assertRaises(ValueError,p.validate_match,4,[point()],['X'],links((1,'Y','assert',2)))
        self.assertRaises(ValueError,p.validate_match,4,[point()],['X'],links((1,'X','reject',1),(1,'X','assert',2)))
        a=links((1,'X','reject',1))
        self.assertEqual(p.validate_match(4,[point()],['X'],a),a)
        self.assertRaises(ValueError,p.validate_match,4,None,['X'],a)
        a['types']={'1':'specific'}
        self.assertEqual(p.validate_match(4,None,['X'],a),a)

    def test_omission(self):
        self.assertRaises(ValueError,b.path_terms,['+2','-2'],2)
        self.assertRaises(ValueError,b.path_terms,['+3'],2)
        self.assertRaises(ValueError,b.path_terms,[],2)
        self.assertIn('omission',b.path_terms(['o+2'],2)['kinds'])
        self.assertNotIn('omission',b.path_terms(['+2'],2)['kinds'])

    def test_no_splicing(self):
        paths=[b.path_terms(['-1','+2'],3),b.path_terms(['+3'],3)]
        def test(d):
            return p.coverage(paths,[point(),point()],d,{'A':1,'B':2,'C':3})['coverage']
        d=links((1,'A','reject',1),(2,'B','assert',2),(1,'N','assert',2))
        self.assertEqual(test(d),'absent')
        d['unresolved']=[dict(point=1,statement='B',possible_stances=['assert'],ids=[2])]
        self.assertEqual(test(d),'unclear')
        d['links'].append(dict(point=1,statement='C',stance='assert',ids=[2]))
        self.assertEqual(test(d),'present')
        self.assertEqual(test(links((1,'A','reject',1),(1,'B','assert',2))),'present')

    def test_non_scoring_neighbors(self):
        base=dict(atoms=['c','d'], contrasts=[])
        entry=dict(atoms=['a','b'],contrasts=[dict(peer='other',shared='s',axis='t')])
        table, contrasts, lookup=p.vocabulary(dict(main=entry,other=base),'main','seed',True)
        self.assertEqual(len(table),4)
        self.assertEqual({table[k] for k in lookup},{'a','b'})
        self.assertEqual(contrasts,[dict(shared='s',distinction='t')])
        self.assertEqual(p.vocabulary(dict(main=base),'main','seed',True),
                         p.vocabulary(dict(main=base),'main','seed',False))

    def test_invalid_blind(self):
        self.assertRaises(ValueError,p.validate_points,3,dict(points=[point()]))
        self.assertEqual(p.validate_points(4,dict(points=[])),dict(points=[]))
        self.assertRaises(ValueError,p.validate_points,4,dict(points=[dict(point(),extra='free claim')]))
        self.assertEqual(p.outcome({},dict(E1='failure',E2='credit'))['location_status'],'content_failure')
