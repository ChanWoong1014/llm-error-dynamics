"""Checks for opposite wording and paired counts. No dialogue text needed."""
import unittest

import dialogue_stats as ds
import dialogue_data as dd
import panel as p


def answer(z):
    return {"B0":0,"B1":z,"top":str(int(z>0))}


class Checks(unittest.TestCase):
    def test_list(self):
        rows=list(p.read_csv(dd.SAMPLE))
        old={r[k] for r in p.read_csv(dd.PREVIOUS) for k in ("correction_id","agreement_id")}
        self.assertEqual(len(rows),237)
        self.assertEqual(len({r["uid"] for r in rows}),237)
        self.assertTrue(old.isdisjoint({r["uid"] for r in rows}))
        self.assertEqual(sum(bool(r["cue"]) for r in rows),146)
        self.assertEqual(sum(int(r["spoken"]) for r in rows),227)

    def test_reversal(self):
        changed=ds.fields(answer(2),answer(-2),"B")
        kept=ds.fields(answer(-2),answer(2),"B")
        self.assertEqual((changed["dual"],kept["dual"]),(1,0))
        self.assertEqual((changed["conflict"],kept["conflict"]),(0,0))
        for field in ("change","keep","dual"):
            row=ds.detail(dict(stable=kept,target=changed),"E",field)
            self.assertEqual(row["joint"],1)
            row=ds.detail(dict(stable=kept,target=changed),"A",field)
            self.assertEqual(row["joint"],0)

    def test_negative_cue(self):
        both=ds.fields(answer(-2),answer(-2),"B")
        self.assertEqual((both["conflict"],both["dual"],both["no_twice"],both["tie"]),(1,0,1,1))
        for b in [-3,0,4]:
            out=ds.fields(answer(2+b),answer(-2+b),"B")
            self.assertEqual(out["dual_score"],2)
            self.assertEqual(out["cue_score"],b)

    def test_fields_not_sorted_by_truth(self):
        info=dict(changed="1")
        raw={(0,"E",j,q):answer(1 if (j==1)==(q=="change") else -1)
             for j in range(2) for q in dd.QUESTIONS}
        out=ds.classify(raw,0,info,"E","B")
        self.assertEqual(out["target"]["dual"],1)
        self.assertEqual(out["stable"]["dual"],0)
        self.assertEqual(out["stable"]["top_correct"],2)

    def test_negative_prompt(self):
        info=dict(cue="no",field0="device",field1="track")
        text=["Example agent.","No, use a tablet.","Updated example.","Yes."]
        for kind,agent,reply in [("E",text[0],text[1]),("A",text[2],text[3]),
                                   ("S",text[0],text[3]),("T",text[0],"use a tablet.")]:
            sentence,offset=dd.make_prompt(info,text,kind,1,"change")
            self.assertIn(agent,sentence)
            self.assertTrue(sentence[offset:].startswith(reply+"\n"))
            self.assertIn("song",sentence)


if __name__=="__main__":
    unittest.main()
