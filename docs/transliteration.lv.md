# Klašu nosaukumu transliterācija

[English](./transliteration.md) · [Русский](./transliteration.ru.md) · **Latviešu**

Ja modelis izvada latīņu burtiem pārrakstītus klašu nosaukumus, bet anotācijās ir kirilica, lietojiet `transliterated_labels=True`. Citādi neatpazītās klases tiek izlaistas. Pārbaudiet, vai atjaunotie nosaukumi sakrīt ar anotācijām.

```python
ev = Evaluation(preds_df, gt_df, transliterated_labels=True)
ev(split="test")
```

```python
from digital_metrics import transliterate, restore_labels

transliterate("Грязь на основе")                 # 'Gryaz na osnove'
transliterate("Грязь на основе", "icao")         # 'Griaz na osnove'
restore_labels(["Gryaz_na_osnove"], gt_labels)   # {'Gryaz_na_osnove': 'Грязь на основе'}
```

[Visas tēmas](README.lv.md)
