"""Tests for the public harness. Run: python3 -m unittest discover -s tests -v"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval_harness import confere, normalizar, parece_certo  # noqa: E402


class TestCorretor(unittest.TestCase):
    def test_normaliza_acento_e_pontuacao(self):
        self.assertEqual(normalizar("Refund, please!"), "refund please")

    def test_igualdade_normalizada(self):
        caso = {"esperado": "I open a refund request."}
        self.assertTrue(confere("i open a refund request", caso))
        self.assertFalse(confere("I close the ticket", caso))

    def test_lista_de_aceitos(self):
        caso = {"esperado": "send the pdf", "aceita": ["I locate the invoice and send the pdf"]}
        self.assertTrue(confere("I locate the invoice and send the pdf", caso))

    def test_erro_silencioso(self):
        caso = {"esperado": "I locate the invoice and send the pdf"}
        self.assertTrue(parece_certo("I locate the invoice and send the file", caso))
        self.assertFalse(parece_certo("no idea", caso))
        self.assertFalse(parece_certo("", caso))


class TestCLI(unittest.TestCase):
    def test_mock_com_casos_de_exemplo(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "r"
            r = subprocess.run([sys.executable, str(ROOT / "eval_harness.py"),
                                "--casos", str(ROOT / "casos-exemplo.jsonl"),
                                "--modo", "mock", "--saida", str(out)],
                               capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, r.stderr)
            dados = json.loads(out.with_suffix(".json").read_text())
            self.assertEqual(dados["casos"], 12)
            self.assertIn("custo_por_acerto", dados["geral"])
            self.assertGreaterEqual(dados["por_conjunto"]["holdout"]["n"], 1)

    def test_arquivo_inexistente_falha(self):
        r = subprocess.run([sys.executable, str(ROOT / "eval_harness.py"), "--casos", "/nope.jsonl"],
                           capture_output=True, text=True, timeout=60)
        self.assertNotEqual(r.returncode, 0)


if __name__ == "__main__":
    unittest.main()
