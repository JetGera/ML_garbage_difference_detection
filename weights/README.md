# Váhy: čo je čo a čo inštalovať

## ✅ Od 25.10.2026 predvolene `p16_full_s0` (s BePLi), len nekomerčná verzia

Rozhodnutie vlastníka: kým neexistuje komerčné použitie, inštalujú sa najlepšie váhy. Zlepšenie
je dokázané len krížovou validáciou podľa scén (hotové modely ho neukázali):

| | IoU, hotová / CV | verdikt (τ 0.265 / 0.125), hotová / CV |
|---|---|---|
| **`p16_full_s0`** (naše + DWSD + BePLi) — predvolene | 0.717 / **0.611** | 0.890 / **0.827** |
| `p4_mix_s0` (naše + DWSD) — komerčná alternatíva | 0.686 / 0.490 | 0.873 / 0.779 |
| `yolo26m_seg_custom` (pôvodná, vlastné staré následné spracovanie) | 0.399 / 0.393 | 0.827 / 0.747 |

Verdikt od 01.11.2026 — s EfficientNet doladeným na výrezoch (P37): `efficientnet_best.pt` = P37 all s0,
predchádzajúci — `efficientnet_pre_p37.pt` (s ním bolo 0.835 / 0.803, 0.787 / 0.723, 0.724 / 0.739). Podrobne — `AI/experiments.md`, 01.11.2026.

Následné spracovanie masiek z 30.10.2026 (zlepovanie kusov atď., P33–P36). CV: IoU +0.122
(p = 0.0002, lepšie vo všetkých 5 foldoch), verdikt 11 : 1 (p = 0.006). Prepočet:
`python tools/freeze_summary.py` v prostredí `projekt-base`. Čísla po oprave masiek
scény 43 a čistom prepočte P31/P32 (`AI/experiments.md`, 25.10.2026).

**Licencia.** BePLi v2 — CC BY-NC-SA 4.0 (doi 10.17882/96963): váhy považujeme za odvodené,
len nekomerčné použitie; pri šírení váh — rovnaká licencia a uvedenie
zdroja. Pre komerčný variant: `YOLO26_SEG_WEIGHTS=.../p4_mix_s0_best.pt` (DWSD — CC BY 4.0),
kód sa nemení. Nezávisle od váh: Ultralytics YOLO — AGPL-3.0 (server dostupný cez sieť
musí zverejniť zdrojové kódy, inak je potrebná licencia Ultralytics).

*Všetko nižšie je história výberu, s číslami v čase zápisu.*

---

Čísla zmerané `tools/eval_cv.py` na **55 označených dvojiciach**, na opravenom kóde (po
17.09.2026). Predchádzajúce čísla z 52 dvojíc s nimi nie sú porovnateľné — pozri `AI/experiments.md`, záznam
«revízia kódu na klastri». `eval_cv` model po foldoch nepretrénuje: 45 z 55 dvojíc je z
trénovacích scén, takže všetky IoU nižšie sa hodia na porovnanie váh medzi sebou, no nie ako
očakávanie na novom mieste. To dáva krížová validácia podľa scén (P19): **0.480** pre recept
dodávky (`tools/eval_scene_cv.py`, `results/cv/scene_cv.json`).

## ⚠️ Od 26.09.2026 sú iné filtre následného spracovania — čísla nižšie sú zmerané so starými

Filtre „obrovských“ masiek a veľkých jednotvárnych škvŕn sú vypnuté: na kopách odpadu
vyhadzovali masku, ktorú model našiel správne. Pre dodávané váhy `p4_mix_s0`:

| | staré filtre | nové (dodávka) |
|---|---|---|
| IoU, 55 scén | 0.6074 | **0.6774** (Wilcoxon p = 0.028) |
| vyvážená presnosť verdiktu | 0.806 | **0.829** |
| špecifickosť | 0.887 | 0.919 |

Cena — scéna 11 (žltý piknikový stôl sa znova pokladá za odpad). Návrat:
`YOLO26_HUGE_FILTER=1 YOLO26_LARGE_BLOB_FILTERS=1`. Podrobne — `AI/experiments.md`,
záznam «najhoršie scény zabíjajú FILTRE».

Tabuľky nižšie sú ponechané tak, ako sú, a sú porovnateľné **medzi sebou**, ale nie s novými číslami.

## Dve vetvy váh a prečo sú dve

Najlepší detektor podľa oboch metrík je natrénovaný s externým datasetom **BePLi v2** pod licenciou
**CC BY-NC-SA 4.0** — nekomerčnou, s dedením. Váhy toto obmedzenie dedia:
pre diplomovú prácu a výskum sa hodia pri uvedení zdroja, pre komerčné
nasadenie aplikácie nie.

Preto sa vetvy držia oddelene a jednu druhou nahrádzať nemožno:

| vetva | detektor | licencia dát | kde sa používa |
|---|---|---|---|
| **dodávaná** | `p4_mix_s0_best.pt` | naše dáta + DWSD (CC BY 4.0) | aplikácia, predvolená konfigurácia |
| **výskumná** | `p16_full_s0_best.pt` | to isté + BePLi (CC BY-NC-SA 4.0) | kapitola o výsledkoch, strop metódy |

Rozdiel medzi nimi je cena licenčného obmedzenia a treba ho v práci uviesť:

| | dodávaná | výskumná | rozdiel |
|---|---|---|---|
| IoU | 0.6074 | **0.6489** | +0.042 |
| vyvážená presnosť | 0.808 | **0.853** | +0.045 |
| úplnosť | 0.729 | 0.771 | +0.042 |
| špecifickosť | 0.887 | 0.935 | +0.048 |
| brána chybne zamieta | 9 zo 70 | 7 zo 70 | −2 |
| falošné „upratané“ na čistých scénach | 50 % | **0 %** | −50 p. b. |

⚠️ **Žiaden z týchto rozdielov nie je štatisticky dokázaný.** Párový test podľa IoU dáva
p po korekcii 1.000; McNemar podľa verdiktu na 132 pozíciách — p = 0.065 oproti
`p4_ours_only_s1` a 0.424 oproti `p13_mixv2_s1`. Rozdiel 0.045 vo vyváženej
presnosti je asi štyri zmenené rozhodnutia zo 132; na takom základe víťaza
neohlasujú.

Poctivá formulácia: **výskumná vetva vedie vo všetkých porovnaniach a ani raz
neprehráva viac sporných rozhodnutí, než vyhráva (9:5, 9:2, 10:3), ale dôkazom
to nie je.** Rozdiel podávať ako pozorovaný, nie ustálený.

Mechanizmus je pritom vidieť v logu a na šum nevyzerá: detektor z výskumnej vetvy
je citeľne menej často slepý na snímke „pred“ — 10. percentil istoty **0.455** oproti 0.276.
Sto štyritisíc označených objektov cudzej domény naučilo rozlišovať odpad od pozadia
lepšie než našich 596 dlaždíc.

Čísla verdiktu sú vypočítané na populácii **bez self-dvojíc** (70 pozitívnych a 62 tvrdých
negatívnych). Self-dvojice (before↔before) dávajú nulový úbytok plochy analyticky,
ich zahrnutie uľahčuje množinu a nadsadzuje špecifickosť asi o 0.03 — do práce
ide prísne číslo a populáciu treba uvádzať vedľa neho.

## Dodávané váhy

| úloha | súbor | odkiaľ sa berie |
|---|---|---|
| detektor | **`p4_mix_s0_best.pt`** | `yolo26_seg/config.py`, prekrýva sa `YOLO26_SEG_WEIGHTS` |
| znečistenie | `efficientnet_best.pt` | prekrýva sa `EFFICIENTNET_CLS_WEIGHTS` |
| príslušnosť dvojice | CLIP, sťahuje sa pri prvom spustení | `api/.env`, časť relevance |
| zhoda scén | LoFTR (kornia), sťahuje sa pri prvom spustení | `SCENE_MATCH_BACKEND` |

### Prečo je detektorom práve `p4_mix_s0`, a nie najlepší podľa IoU

Kandidáti bez licenčného obmedzenia (vetva `p16_*` je vyňatá vyššie):

| kandidát | IoU | vyváž. presnosť | poznámka |
|---|---|---|---|
| `p13_mixv2_s1` | **0.6636** | **0.822** | najlepší jednotlivý, ale priemer cez 4 seedy je 0.5661 pri rozptyle 0.077 |
| `p4_ours_only_s1` | 0.6341 | 0.809 | jediný vydarený seed konfigurácie s priemerom 0.4687 a rozpadnutým behom |
| **`p4_mix_s0`** | 0.6074 | 0.808 | priemer cez seedy 0.6047 pri rozptyle 0.005 |
| `p2_c6_s1` | 0.5825 | 0.817 | víťaz prehľadávania hyperparametrov |
| `yolo26m_seg_custom` | 0.3921 | 0.772 | pôvodný model, do 3 sekúnd sa nezmestí |

`p13_mixv2_s1` je lepší než dodávané váhy podľa oboch metrík a rozdiel **leží presne na hranici
významnosti**: ΔIoU 0.0562, 95 % interval [0.018, 0.105], párový Wilcoxonov test p = 0.0085.
Po Holmovej korekcii výsledok závisí od toho, voči ktorému behu sa zostavuje
rodina porovnaní: od lídra p = 0.043 (významné), od dodávaných p = 0.085 (nie).
Vyberať z dvoch tabuliek tú, ktorá sa hodí viac, nemožno — je to presne tá manipulácia, proti ktorej
korekcia existuje. V práci uvádzať nekorigované p s veľkosťou účinku a
výhradou o hranici.

Rozhodnutie sa neopiera o tento test, ale o reprodukovateľnosť: rozptyl medzi seedmi pri
`p4_mix_s0` je 0.005, pri `p13_mixv2` 0.077 pri štyroch seedoch. Najlepší jednotlivý beh
neznamená najlepšiu konfiguráciu.

Voči pôvodnému modelu dodávané váhy vyhrávajú, ale číslo zlepšenia treba brať
z krížovej validácie podľa scén. Hotové modely na 55 dvojiciach dávajú ΔIoU +0.285, p = 2·10⁻⁷, avšak
dodávka na svojich trénovacích scénach je nadsadená o 0.246, a pôvodný model si scény takmer
nezapamätal (0.392 hotový oproti 0.386 v CV). Poctivo, oba recepty v CV na tých istých foldoch:

- **0.386 → 0.480, ΔIoU +0.093, 95 % interval [0.007, 0.180], Wilcoxon p = 0.0055**,
  lepšie na 38 z 55 dvojíc (s rovnakými filtrami +0.072, p = 0.032);
- verdikt, oba recepty v CV: 0.711 → 0.776, +0.065, McNemar 17 : 9, p = 0.17 — **v prospech
  dodávky, ale nedokázané**. 0.763 → 0.850 (McNemar p = 0.035) sa vzťahuje na hotové modely
  na známych scénach.

Predchádzajúci riadok «0.237 → 0.550 na 10 scénach, ktoré nevidel žiaden model» bol chybou:
pôvodný model sa učil na inom splite a videl 8 z týchto 10 scén. Prepočet všetkého:
`python tools/freeze_summary.py` v prostredí `projekt-base`. So starými filtrami bolo
ΔIoU +0.2154.


Počíta sa párovým porovnaním: `python tools/compare_runs.py --baseline p4_mix_s0 <metrics.json...>`.
Porovnávať okrajové rozptyly („intervaly sa prekrývajú, teda sa nedajú rozlíšiť“) tu nemožno:
kandidáti sa merajú na tých istých scénach, náročnosť scény sa v rozdiele vyruší
a rozptyl rozdielu je 1.5–2-krát menší.

## Spustenie na 8 GB VRAM

Zmerané na RTX 4060 Laptop, scény 12 Mpx (15 dlaždíc):

| | hodnota |
|---|---|
| VRAM, detektor | 4.29 GB z 8 |
| VRAM, úplný hybrid | **4.87 GB z 8** |
| čas na dvojicu, hybrid | 7.9 s |
| čas na dvojicu, detektor, prekrytie 0.15 | 6.2 s |
| načítanie modelov (jednorazovo) | 0.55 s |

Pamäte je dosť s rezervou viac než 3 GB. Na notebooku má zmysel nastaviť
`YOLO26_TILE_OVERLAP=0.15` — kvalita sa nemení (IoU 0.5933 oproti 0.5935), a čas
klesá o 17 %.

Pre porovnanie, ten istý hybrid na H200 klastra pri konečnom nastavení (26.09.2026):
**medián 1.5 s, najhoršia dvojica 2.8 s** bez zápisu artefaktov — takto funguje aplikácia;
so zápisom piatich PNG medián 2.3 s, najhoršia dvojica 3.1 s. Limit „do 3 sekúnd“ sa vzťahuje
na klaster, notebook je demonštračný.

## Prepísanie cez premenné prostredia

| premenná | účel | predvolene |
|---|---|---|
| `YOLO26_SEG_WEIGHTS` | váhy detektora | `p4_mix_s0_best.pt` |
| `YOLO26_TILE_OVERLAP` | prekrytie dlaždíc | 0.30 |
| `YOLO26_TILE_BATCH` | veľkosť dávky dlaždíc (4 — optimum, 8 — to isté, 12 trikrát pomalšie) | 4 |
| `YOLO26_MASK_BUDGET_MB` | rozpočet zásobníka masiek, MB | 2000 |
| `YOLO26_HUGE_FILTER` | obmedzenie „obrovských“ masiek | 0 (vypnuté od 26.09) |
| `YOLO26_LARGE_BLOB_FILTERS` | vyhadzovanie veľkých jednotvárnych škvŕn | 0 (vypnuté od 26.09) |
| `YOLO26_SMALL_BLOB_FILTERS` | vyhadzovanie kamienkov a bodiek | 1 |
| `EFFICIENTNET_CLS_WEIGHTS` | váhy klasifikátora znečistenia | — |
| `EFFNET_CROP_MAX_COUNT` | výrezov na snímku | 15 |
| `EFFNET_CROP_SCALES` | mierky výrezov | 0.22,0.34,0.48,0.64 |
| `CHANGEFORMER_WEIGHTS`, `SIAMESE_UNET_WEIGHTS` | váhy porovnávacích metód | — |

## Čo v dodávke NIE JE a prečo

- **`.onnx` a `.engine`** — zmerané, že nepomáhajú: TensorRT je o 3 % pomalší než PyTorch
  v rovnakej konfigurácii, ONNX cez onnxruntime je 6-krát pomalší. Engine TensorRT je navyše
  viazaný na kartu a verziu knižnice. Jediné plus — dvakrát menej VRAM (2.5 GB oproti 4.3).
- **Váhy trénované s BePLi** — pozri časť o dvoch vetvách vyššie. Ležia vedľa
  (`p16_full_*_best.pt`), ale do predvolenej konfigurácie sa nedosadzujú. Aby sa nimi dalo
  niečo spustiť, stačí `YOLO26_SEG_WEIGHTS=.../p16_full_s0_best.pt` — kód váhy
  nemá zadané natvrdo.
- **Viactriedny model** — nie je na čom trénovať: ľudí sú 2 scény z 55, jesenných scén s lístím nie sú.

## Váhy porovnávacích metód (pre kapitolu 5)

| metóda | IoU cez spoločný protokol | poznámka |
|---|---|---|
| ChangeFormer, doladený | 0.2196 | vlastná validácia metódy ukazovala 0.597 — nie je porovnateľné |
| Siamese U-Net, doladený | 0.0288 | doladenie nepomohlo |

Oba sú výrazne pomalšie než detektor: 4.5 s a 8.1 s na dvojicu oproti 1.4 s.
