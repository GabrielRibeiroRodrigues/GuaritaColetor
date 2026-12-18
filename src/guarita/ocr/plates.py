"""Regras de placa (origem: GuaritaLeitor09-07/util.py), com correções:

- limpeza mantém só A-Z/0-9 (o ponto da placa antiga "PWS·4919", espaços etc. descartavam a leitura);
- procura a placa dentro do texto (o OCR às vezes junta placa e cidade: "PWS4919 MG-GUAXUPE");
- letra lida em posição de número agora é convertida (antes "QWY2A7G"/"ABC12S4" iam assim ao painel);
- placa antiga x Mercosul é decidida pelo que o OCR leu na 5ª posição (letra -> Mercosul), para a
  conversão não estragar Mercosul legítima ("ABC1A23" virando "ABC1423");
- confusões comuns a mais: Z<->2, T<->7, D/Q->0.
"""
from __future__ import annotations

import logging
import re
import string

log = logging.getLogger(__name__)

CHAR_TO_INT = {'O': '0', 'I': '1', 'J': '3', 'A': '4', 'G': '6', 'S': '5', 'B': '8',
               'Z': '2', 'T': '7', 'D': '0', 'Q': '0'}
INT_TO_CHAR = {'0': 'O', '1': 'I', '3': 'J', '4': 'A', '6': 'G', '5': 'S', '8': 'B',
               '2': 'Z', '7': 'T'}

PALAVRAS_IGNORAR = frozenset({
    'BRASIL', 'MERCOSUL', 'BRAZIL',
    'SP', 'SAOPAULO', 'RJ', 'RIODEJANEIRO', 'MG', 'MINASGERAIS',
    'ES', 'ESPIRITOSANTO', 'PR', 'PARANA', 'SC', 'SANTACATARINA', 'RS', 'RIOGRANDEDOSUL',
    'MS', 'MATOGROSSODOSUL', 'MT', 'MATOGROSSO', 'GO', 'GOIAS', 'DF', 'DISTRITOFEDERAL',
    'BA', 'BAHIA', 'SE', 'SERGIPE', 'AL', 'ALAGOAS', 'PE', 'PERNAMBUCO', 'PB', 'PARAIBA',
    'RN', 'RIOGRANDEDONORTE', 'CE', 'CEARA', 'PI', 'PIAUI', 'MA', 'MARANHAO', 'TO', 'TOCANTINS',
    'PA', 'PARA', 'AP', 'AMAPA', 'RR', 'RORAIMA', 'AM', 'AMAZONAS', 'AC', 'ACRE', 'RO', 'RONDONIA',
    'GUAXUPE', 'MUZAMBINHO', 'NOVAREZENDE', 'SAOPEDRODAUNIAO', 'JURUAIA',
    'PASSOS', 'POCOSDECALDAS', 'VARGINHA', 'ALFENAS', 'LAVRAS', 'UBERLANDIA', 'UBERABA',
    'BELOHORIZONTE', 'JUIZDEFORA', 'MONTESCLAROS', 'DIVINOPOLIS', 'GOVERNADORVALADARES',
    'CAMPINAS', 'RIBEIRAOPRETO', 'FRANCA', 'SAOJOSEDORIOPRETO', 'BAURU',
    'MUNICIPIO', 'ESTADO', 'UF', 'BR',
    'FRENTE', 'TRAS', 'LATERAL', 'AUTO', 'MOTO', 'CAMINHAO', 'CARRO',
})


def is_letter_candidate(char_val: str) -> bool:
    """Letra natural ou número conversível em letra."""
    return char_val.upper() in string.ascii_uppercase or char_val in INT_TO_CHAR


def is_digit_candidate(char_val: str) -> bool:
    """Dígito natural ou letra conversível em dígito."""
    return char_val.isdigit() or char_val.upper() in CHAR_TO_INT


def _fits(text: str, pattern: str) -> bool:
    return all(is_letter_candidate(c) if t == 'L' else is_digit_candidate(c) for c, t in zip(text, pattern))


def license_complies_format(text):
    if not text or len(text) != 7:
        return None
    # A 5ª posição é a única que difere: letra na Mercosul (ABC1D23), número na antiga (ABC1234). Vale o
    # que o OCR leu ali; só se não couber nesse padrão tenta o outro.
    order = ("LLLNLNN", "LLLNNNN") if text[4].isalpha() else ("LLLNNNN", "LLLNLNN")
    for pattern in order:
        if _fits(text, pattern):
            return pattern
    return None


def _naturalness(text: str, pattern: str) -> int:
    """Quantos caracteres já são do tipo certo, sem conversão (desempate entre trechos candidatos)."""
    return sum(is_naturally_correct_for_position(c, t) for c, t in zip(text, pattern))


def _best_window(text: str):
    """(placa corrigida, posição inicial) do melhor trecho de 7 caracteres, ou None."""
    best, best_score = None, -1
    for i in range(len(text) - 6):
        window = text[i:i + 7]
        pattern = license_complies_format(window)
        if pattern:
            score = _naturalness(window, pattern)
            if score > best_score:
                best, best_score = (corrigir_placa(window, pattern), i), score
    return best


def find_plate(text: str) -> str | None:
    """Procura, dentro de um texto já limpo, o trecho de 7 caracteres que forma uma placa válida.

    O OCR às vezes devolve a placa junto com outros textos ("PWS4919MGGUAXUPE", "BRASILABC1D23"):
    entre os trechos válidos fica o que precisa de menos conversões.
    """
    found = _best_window(text)
    return found[0] if found else None


def is_naturally_correct_for_position(char_val: str, target_type: str) -> bool:
    if target_type == 'L':
        return char_val.isalpha() and char_val.upper() in string.ascii_uppercase
    if target_type == 'N':
        return char_val.isdigit()
    return False


def format_char(char_val: str, target_type: str) -> str:
    """Corrige um caractere para letra ('L') ou dígito ('N'), de forma conservadora."""
    char_upper = char_val.upper()

    if is_naturally_correct_for_position(char_upper, target_type):
        return char_upper

    if target_type == 'L':
        if char_val in INT_TO_CHAR:
            converted = INT_TO_CHAR[char_val]
            log.debug("Convertendo número '%s' para letra '%s'", char_val, converted)
            return converted
        if char_upper.isalpha():
            return char_upper
        log.debug("Caractere '%s' mantido sem conversão (posição de letra)", char_val)
        return char_upper

    if target_type == 'N':
        # Posição de número (a letra da Mercosul é a posição 'L' do padrão LLLNLNN, tratada acima).
        # Antes a letra era "mantida" aqui e placas como QWY2A7G/ABC12S4 iam assim para o painel.
        if char_upper in CHAR_TO_INT:
            converted = CHAR_TO_INT[char_upper]
            log.debug("Convertendo '%s' para número '%s' (ambíguo)", char_upper, converted)
            return converted
        if char_val.isdigit():
            return char_val
        log.debug("Caractere '%s' mantido sem conversão (posição de número)", char_val)
        return char_upper

    return char_upper


def corrigir_placa(text: str, pattern_code) -> str:
    if not pattern_code or len(text) != 7:
        return text.upper()
    if pattern_code not in ("LLLNNNN", "LLLNLNN"):
        return text.upper()

    corrected = list(text)
    for i in range(7):
        corrected[i] = format_char(corrected[i], pattern_code[i])
    final_plate = "".join(corrected)
    if final_plate != text:
        log.debug("Placa corrigida '%s' -> '%s' (%s)", text, final_plate, pattern_code)
    return final_plate


def limpar_texto_placa(texto: str) -> str:
    """Só letras A-Z e dígitos: tira hífen, o ponto do meio da placa antiga (·), espaços, acentos etc."""
    return re.sub(r"[^A-Z0-9]", "", (texto or "").upper())


def read_plate_from_detections(detections):
    """Lógica de ler_placas2() aplicada à saída do PaddleOCR (results[0]).

    Retorna (placa, score) ou (None, None).
    """
    if not detections:
        return None, None

    if len(detections) > 1:
        try:
            ordered = sorted(detections, key=lambda det: (det[0][0][0], det[0][0][1]))
        except TypeError:
            ordered = detections

        texts, scores, owner = [], [], []   # owner[k] = de qual caixa veio o k-ésimo caractere
        for item in ordered:
            processed = limpar_texto_placa(item[1][0])
            if processed and processed not in PALAVRAS_IGNORAR:
                owner.extend([len(texts)] * len(processed))
                texts.append(processed)
                scores.append(item[1][1])

        if texts:
            found = _best_window("".join(texts))
            if found:
                plate, start = found
                used = sorted(set(owner[start:start + 7]))       # só as caixas que formam a placa
                return plate, sum(scores[i] for i in used) / len(used)

    for item in detections:
        plate = find_plate(limpar_texto_placa(item[1][0]))
        if plate:
            return plate, item[1][1]

    return None, None
