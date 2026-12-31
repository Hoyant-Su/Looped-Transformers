import unittest,sys,pathlib,random
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from account import summarize,fixtures

class AccountingTest(unittest.TestCase):
    def test_matched_mean(self):
        x,y=[summarize(t) for t in fixtures().values()]
        self.assertEqual(x['mean_product_pairs'],y['mean_product_pairs'])
        self.assertGreater(y['exact_pairs'],x['exact_pairs'])
        self.assertEqual(x['exact_pairs'],x['mean_product_pairs'])
    def test_population_covariance(self):
        for seed in range(10):
            rng=random.Random(seed)
            q=[[rng.randrange(32) for _ in range(3)] for _ in range(7)]
            k=[[rng.randrange(32) for _ in range(3)] for _ in range(7)]
            r=summarize(q,k)
            for t,s in enumerate(r['steps']):
                brute=sum(q[i][t]*k[i][t] for i in range(7))
                self.assertEqual(brute,s['exact_pairs'])
                self.assertAlmostEqual(s['mean_product_pairs']+7*s['population_covariance'],brute)
                self.assertGreaterEqual(s['padded_pair_slots'],brute)
    def test_negative_covariance(self):
        r=summarize([[12],[1]],[[1],[12]])
        self.assertLess(r['exact_pairs'],r['mean_product_pairs'])
    def test_frozen_zero(self):
        self.assertEqual(summarize([[4,0],[4,4]])['exact_pairs'],48)
    def test_validation(self):
        for x in [[],[[]],[[1],[]],[[1.0]],[[-1]],[[True]]]:
            with self.assertRaises(ValueError):summarize(x)
    def test_projection_convention(self):
        r=summarize([[4]],width=2,ff=3)
        self.assertEqual(r['exact_flops'],4*2*16+8*4*4+4*2*3*4)
if __name__=='__main__':unittest.main()
