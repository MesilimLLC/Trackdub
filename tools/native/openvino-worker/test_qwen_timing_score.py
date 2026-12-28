import unittest
from qwen_timing_score import score

def reference():
    return {"schemaVersion":1,"referenceKind":"controlled-synthetic-known-placement","sampleRate":1000,"durationSamples":1000,"fixtureSha256":"a"*64,
            "words":[{"text":"one","startSample":100,"endSample":300},{"text":"two","startSample":400,"endSample":600}]}
def word(text,start,end):
    return {"text":text,"startSeconds":start,"endSeconds":end}

class ScoreTests(unittest.TestCase):
    def test_exact(self):
        result=score(reference(),[word("One",.1,.3),word("two",.4,.6)],"a"*64)
        self.assertEqual(result["coverage"],1); self.assertAlmostEqual(result["boundaryMaeMs"],0)
    def test_missing_and_extra_words(self):
        result=score(reference(),[word("one",.14,.34),word("extra",.35,.38)],"a"*64)
        self.assertEqual(result["coverage"],.5); self.assertEqual(result["unmatchedReferenceWords"],1)
        self.assertEqual(result["unmatchedPredictedWords"],1); self.assertAlmostEqual(result["boundaryMaeMs"],40)
    def test_timing_shift(self):
        result=score(reference(),[word("one",.2,.4),word("two",.5,.7)],"a"*64)
        self.assertAlmostEqual(result["boundaryMaeMs"],100); self.assertEqual(result["within80msFractionAllReferenceBoundaries"],0)
    def test_no_match_null(self):
        result=score(reference(),[word("wrong",.1,.3)],"a"*64)
        self.assertEqual(result["coverage"],0); self.assertIsNone(result["boundaryMaeMs"])
    def test_invalid_hash_or_draft(self):
        with self.assertRaises(ValueError): score(reference(),[],"b"*64)
        r=reference();r["referenceKind"]="draft"
        with self.assertRaises(ValueError): score(r,[],"a"*64)
    def test_human_gold_requires_review_evidence(self):
        r=reference();r["referenceKind"]="human-adjudicated"
        with self.assertRaises(ValueError): score(r,[],"a"*64)
    def test_nonfinite(self):
        with self.assertRaises(ValueError): score(reference(),[word("one",float("nan"),.3)],"a"*64)
    def test_punctuation_only_prediction_is_unmatched(self):
        result=score(reference(),[word("one",.1,.3),word("...",.31,.32),word("two",.4,.6)],"a"*64)
        self.assertEqual(result["predictedWords"],3); self.assertEqual(result["unmatchedPredictedWords"],1)
        self.assertEqual(result["coverage"],1)
    def test_punctuation_only_gold_rejected(self):
        r=reference();r["words"][0]["text"]="..."
        with self.assertRaises(ValueError): score(r,[],"a"*64)
    def test_repeated_words(self):
        r=reference();r["words"][1]["text"]="one"
        result=score(r,[word("one",.4,.6)],"a"*64)
        self.assertEqual(result["coverage"],.5)
        # Tie resolution is text/order only, never timestamp proximity.
        self.assertEqual(result["matchedWords"],1)
        self.assertAlmostEqual(result["startMaeMs"],300)
        self.assertAlmostEqual(result["endMaeMs"],300)

if __name__=="__main__": unittest.main()