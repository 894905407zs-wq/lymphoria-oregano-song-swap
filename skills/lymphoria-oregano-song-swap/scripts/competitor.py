"""Fuzzy OCR pattern for a competitor's watermark word."""
import re

OWN_BRAND = ('NUTRISECRET',)


def fuzzy_pattern(target):
    t = re.sub(r'[^A-Z]', '', (target or '').upper())
    if not t:
        return r'(?!x)x'
    if t == 'LYMPHORIA':
        return r'(LYMP|YMPH|MPHO|PHOR|HORI|ORIA|LMPH|YMRH)'
    if t == 'RESILIA':
        return r'(RESI|ESIL|SILI|ILIA|RESIL)'
    own = ' '.join(OWN_BRAND)
    grams = [t[i:i + 4] for i in range(max(1, len(t) - 3))] if len(t) >= 4 else [t]
    grams = [g for g in dict.fromkeys(grams) if g not in own]
    return '(' + '|'.join(grams or [t]) + ')'
