"""Exercise the development-only synchrony runner without any models or private media."""
import json
import random
import subprocess
import tempfile
import unittest
from pathlib import Path

RUNNER = Path(__file__).resolve().parents[1] / "associate-speakers.cs"


class SynchronyTests(unittest.TestCase):
    def test_controls(self):
        rng = random.Random(42)
        motion = [rng.random() * .4 for _ in range(96)]

        def case(name, values, isolated=False):
            return dict(Name=name, VideoSha256="a" * 64, IsolatedTurn=isolated,
                        Tracks=[dict(Track="face", StartFrame=5, Apertures=values)],
                        Channels=[dict(Channel="voice", Rms=[0.] * 7 + [x*x for x in values])])

        cases = [case("aligned", motion), case("isolated", motion, True),
                 case("periodic", [i / 20 for i in range(6)] * 16),
                 case("partial", motion[:48] + [0.] * 48), case("still", [.2] * 96),
                 case("cut", motion), case("duplicate-face", motion),
                 case("duplicate-channel", motion), case("missing", motion),
                 case("silent", motion), case("shift", motion)]
        cases[5]["Tracks"] = [dict(Track=str(i), StartFrame=5+i, Apertures=motion[i:i+48])
                              for i in (0, 48)]
        cases[6]["Tracks"].append(dict(cases[6]["Tracks"][0], Track="other"))
        cases[7]["Channels"].append(dict(cases[7]["Channels"][0], Channel="other"))
        cases[8]["Tracks"] = []
        cases[9]["Channels"][0]["Rms"] = [0.] * 103
        cases[10]["Tracks"][0]["Apertures"] = motion[25:] + motion[:25]
        with tempfile.TemporaryDirectory() as temp:
            source, result = Path(temp)/"cases.json", Path(temp)/"results.json"
            source.write_text(json.dumps(cases), encoding="utf-8")
            subprocess.run(["dotnet", "run", "--file", str(RUNNER), "--", str(source),
                            str(result)], check=True, cwd=temp)
            rows = json.loads(result.read_text(encoding="utf-8"))
        self.assertEqual(len(rows), len(cases))
        for row, original in zip(rows, cases):
            self.assertEqual(len(row["Matches"]), len(original["Channels"]))
            for match in row["Matches"]:
                if row["Name"] in ("aligned", "isolated"):
                    self.assertEqual(match["ProposedTrack"], "face")
                    self.assertEqual(match["LagFrames"], 2)
                else:
                    self.assertIsNone(match["ProposedTrack"], row["Name"])


if __name__ == "__main__":
    unittest.main()
