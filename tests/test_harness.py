"""Testes do kit. Rodar: python3 -m unittest discover -s tests -v"""
import json, subprocess, sys, tempfile, unittest
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT))
from eval_harness import confere, normalizar, parece_certo  # noqa: E402


class TestCorretor(unittest.TestCase):
    def test_normaliza(self):
        self.assertEqual(normalizar("Refund, please!"), "refund please")

    def test_confere(self):
        self.assertTrue(confere("I open a refund request", {"esperado": "I open a refund request"}))
        self.assertFalse(confere("I close the ticket", {"esperado": "I open a refund request"}))

    def test_erro_silencioso(self):
        caso = {"esperado": "I locate the invoice and send the pdf"}
        self.assertTrue(parece_certo("I locate the invoice and send the file", caso))
        self.assertFalse(parece_certo("no idea", caso))


class TestCLI(unittest.TestCase):
    def test_mock_60_casos(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "r"
            r = subprocess.run([sys.executable, str(KIT / "eval_harness.py"),
                                "--casos", str(KIT / "casos" / "casos-60.jsonl"),
                                "--modo", "mock", "--saida", str(out)],
                               capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, r.stderr)
            dados = json.loads(out.with_suffix(".json").read_text())
            self.assertEqual(dados["casos"], 60)
            self.assertEqual(len(dados["por_classe"]), 6)

    def test_relatorio(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "r"
            subprocess.run([sys.executable, str(KIT / "eval_harness.py"), "--casos",
                            str(KIT / "casos-exemplo.jsonl"), "--modo", "mock", "--saida", str(out)],
                           check=True, capture_output=True, timeout=120)
            md = Path(d) / "rel.md"
            subprocess.run([sys.executable, str(KIT / "gerar_relatorio.py"), str(out) + ".json",
                            "--out", str(md)], check=True, capture_output=True, timeout=60)
            texto = md.read_text()
            self.assertIn("ajuste contra holdout", texto.lower())
            self.assertIn("custo por acerto", texto.lower())


if __name__ == "__main__":
    unittest.main()
