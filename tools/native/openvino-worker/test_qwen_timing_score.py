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
    def test_malformed_reference_raises_value_error(self):
        with self.assertRaises(ValueError): score(["not","a","dict"],[],"a"*64)
        r=reference();del r["fixtureSha256"]
        with self.assertRaises(ValueError): score(r,[],"a"*64)
        r=reference();r["words"]="not-a-list"
        with self.assertRaises(ValueError): score(r,[],"a"*64)
    def test_malformed_word_entries_raise_value_error(self):
        with self.assertRaises(ValueError): score(reference(),[{"text":"one","endSeconds":.3}],"a"*64)
        with self.assertRaises(ValueError): score(reference(),[{"text":123,"startSeconds":.1,"endSeconds":.3}],"a"*64)
        with self.assertRaises(ValueError): score(reference(),["not-a-dict"],"a"*64)
        r=reference();r["words"][0].pop("startSample")
        with self.assertRaises(ValueError): score(r,[],"a"*64)

    def test_review_verified_is_false_for_both_reference_kinds(self):
        self.assertIs(score(reference(),[],"a"*64)["reviewVerified"],False)
        r=reference();r.update(referenceKind="human-adjudicated",reviewStatus="gold",reviewerId="r",
                               annotationRevision="1",attestation="a",reviewedTsvSha256="b"*64)
        self.assertIs(score(r,[],"a"*64)["reviewVerified"],False)
    def test_missing_reference_keys_raise_value_error(self):
        for key in ("fixtureSha256","sampleRate","durationSamples","words"):
            r=reference();del r[key]
            with self.assertRaisesRegex(ValueError,key): score(r,[],"a"*64)
        for key in ("text","startSample","endSample"):
            r=reference();del r["words"][0][key]
            with self.assertRaisesRegex(ValueError,key): score(r,[],"a"*64)
    def test_missing_prediction_keys_raise_value_error(self):
        for key in ("text","startSeconds","endSeconds"):
            w=word("one",.1,.3);del w[key]
            with self.assertRaisesRegex(ValueError,key): score(reference(),[w],"a"*64)
    def test_non_string_text_and_bad_types_raise_value_error(self):
        r=reference();r["words"][0]["text"]=5
        with self.assertRaisesRegex(ValueError,"string text"): score(r,[],"a"*64)
        with self.assertRaisesRegex(ValueError,"string text"): score(reference(),[word(None,.1,.3)],"a"*64)
        with self.assertRaisesRegex(ValueError,"numeric"): score(reference(),[word("one","x",.3)],"a"*64)
        r=reference();r["words"]="nope"
        with self.assertRaisesRegex(ValueError,"list"): score(r,[],"a"*64)
        with self.assertRaisesRegex(ValueError,"list"): score(reference(),None,"a"*64)

if __name__=="__main__": unittest.main()