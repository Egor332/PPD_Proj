# Milestone 4: przewodnik po notebooku

Opis każdej sekcji notebooka [`milestone4.ipynb`](milestone4.ipynb): co robi, co wyświetla i jak to czytać. Liczby pochodzą z ostatniego uruchomienia (16.12.2026), już z wynikami LLM.

**LLM w tym uruchomieniu:** `gemini-3.1-flash-lite` przez API Gemini, temperatura 0, wiadomości wysyłane **paczkami po 100** w jednym zapytaniu (`batch_size: 100` w `configs/llm.json`). Paczki są po to, żeby zmieścić się w darmowym limicie (14 zapytań na minutę).

---

## Przygotowanie (komórka bez numeru)

**Co robi:** importuje kod, wczytuje dane i ustawia stałe (seed 42, 10 000 losowań bootstrapu, próg 0.5).

**Output:** tabela liczebności klas w train, val, train+val, test i całości oraz linijka o sprzęcie.

**Jak czytać:** to kontrola, że dane się zgadzają: w teście 678 ham i 98 spam, czyli około 13% spamu. Informacja o sprzęcie (Intel i7-8550U, 8 rdzeni, Python 3.12) jest wymagana w raporcie przy czasach.

---

## 1. Konfiguracje z wcześniejszych milestone'ów

**Co robi:** wpisuje do zmiennych ustawienia wybrane w M2/M3: P2 oraz M_raw (C=10, `balanced`) i M_P2 (C=5, bez wag). Wczytuje z dysku ich F1 z walidacji i liczy embeddingi MiniLM.

**Output:** brak. Opis konfiguracji jest w markdownowej tabelce nad kodem.

---

## 2. Predykcje testowe modeli klasycznych

**Co robi:** trenuje B0, B1, P1–P3, M_raw i M_P2 na train+val i zapisuje ich odpowiedzi dla 776 wiadomości testowych do `reports/milestone4/test_predictions/`.

**Output:** jedna linijka z informacją, gdzie zapisano predykcje.

**Jak czytać:** to tylko potwierdzenie. Metryki tych modeli są w sekcji 5.

---

## 3. Stabilność: kroswalidacja 5-fold

**Co robi:** dzieli wszystkie 5171 wiadomości na 5 części. Pięć razy trenuje B1, P2, M_raw i M_P2 na 4 częściach i testuje na piątej. Bliskie duplikaty zawsze trafiają do tej samej części. LLM nie jest tu uwzględniony, bo go nie trenujemy.

**Output:**
1. Linijka o grupach: *„5171 records in 5089 groups; 72 groups contain 154 related records”*. Znaczy to, że 154 wiadomości ma bliskiego „bliźniaka” i takie pary trzymamy razem, żeby nie było przecieku.
2. **Tabela podsumowania**, najważniejsze kolumny:
   - `f1_spam_mean` / `f1_spam_std`: średnie F1 z 5 foldów i jego rozrzut. B1: 0.844 ± 0.018, P2: 0.892 ± 0.013, M_raw: 0.929 ± 0.007, M_P2: 0.947 ± 0.006.
   - `delta_f1_mean`: o ile średnio model jest lepszy od B1 w tym samym foldzie.
   - `folds_better` / `folds_worse`: w ilu foldach był lepszy lub gorszy od B1. P2, M_raw i M_P2 mają 5/0.
3. **Tabela F1 po foldach:** wynik każdego modelu w każdym z 5 podziałów.
4. **Wykres pudełkowy:** to samo w formie graficznej.

**Jak czytać:** jeśli model wygrywa z B1 we wszystkich 5 foldach, a odchylenie jest małe, poprawa jest stabilna i nie wynika z jednego szczęśliwego podziału. To odpowiedź na pytanie raportu „czy poprawa jest stabilna?”. Mniejsze `std` oznacza bardziej przewidywalny model, a M_P2 jest najstabilniejszy.

---

## 4. LLM

**Komórka konfiguracji.** Wypisuje dostawcę, model i parametry (`gemini`, `gemini-3.1-flash-lite`, temperatura 0, `batch_size: 100`), czy jest klucz API (`True`), reguły parsowania i treść trzech promptów. To dokumentacja wymagana przez regulamin: dokładny model, prompt, parametry i reguły parsowania.

**Jak działa wysyłanie paczkami.** Jedno zapytanie zawiera 100 wiadomości, każda poprzedzona swoim `record_id`. Model odpowiada jedną linijką na wiadomość: `record_id` i `spam` albo `ham`. Etykiety są dopasowywane po `record_id`. Wiadomości, dla których nie da się odczytać etykiety, są wysyłane ponownie w mniejszej paczce. W trybie few-shot 8 przykładów jest pokazanych modelowi jako jedna przykładowa paczka z odpowiedziami przed właściwym zapytaniem.

**Komórka przykładów few-shot.** Pokazuje 8 przykładów (4 ham, 4 spam) z train. Linijka *„Few-shot examples with a … duplicate in val/test: 0”* potwierdza, że żaden przykład nie jest kopią wiadomości, na której potem oceniamy, czyli nie ma przecieku.

### 4.1 Wybór promptu na walidacji

**Output:** tabela 6 wierszy (3 prompty × zero-shot/few-shot) na 776 wiadomościach walidacyjnych.

| prompt | tryb | F1 | FP | FN |
|---|---|---|---|---|
| v1_minimal | zero-shot | 0.932 | 12 | 2 |
| v1_minimal | few-shot | 0.970 | 4 | 2 |
| **v2_definition** | **zero-shot** | **0.980** | 3 | 1 |
| v2_definition | few-shot | 0.975 | 3 | 2 |
| v3_base_rate | zero-shot | 0.980 | 2 | 2 |
| **v3_base_rate** | **few-shot** | **0.980** | 2 | 2 |

Wybrane prompty: **zero-shot → `v2_definition`**, **few-shot → `v3_base_rate`**. Pod tabelą jest też F1 modeli B1, P2, M_raw i M_P2 na tych samych wiadomościach.

**Jak czytać:**
- najprostszy prompt (`v1_minimal`) bez przykładów robi dużo fałszywych alarmów (12). Definicja spamu albo przykłady few-shot to naprawiają;
- `invalid_responses` = 0 i `api_errors` = 0 we wszystkich przebiegach: każda odpowiedź dała się odczytać;
- różnice między najlepszymi promptami (0.975–0.980) to 1–2 wiadomości, więc wybór jest formalnością.

### 4.2 Test

**Output:**
- tabela 6 przebiegów (2 tryby × 3 powtórzenia): zero-shot F1 **0.965** (FP 5, FN 2), few-shot F1 **0.970** (FP 4, FN 2);
- tabela ze średnią i odchyleniem: odchylenie **0.0** dla obu trybów;
- `identical_answers_across_runs` = **1.0** dla obu trybów.

**Jak czytać:** wszystkie 3 przebiegi dały identyczne odpowiedzi na każdą z 776 wiadomości, więc przy temperaturze 0 i tym modelu wynik był w pełni powtarzalny. Regulamin zastrzega, że nie jest to gwarantowane, i dlatego to mierzymy. Kolumna `response_models` potwierdza, że API faktycznie odpowiadało modelem `gemini-3.1-flash-lite`.

---

## 5. Tabela wyników

**Co robi:** zbiera wszystkie modele w jednej tabeli. To robocza tabela wyników do raportu (`reports/milestone4/results_table.csv`).

| Model | Val F1 | Test F1 [95% CI] | Precision | Recall | FP | FN | CV F1 |
|---|---|---|---|---|---|---|---|
| B0 | – | 0.000 | 0.000 | 0.000 | 0 | 98 | – |
| B1 | 0.817 | 0.842 [0.777, 0.897] | 0.986 | 0.735 | 1 | 26 | 0.844 ± 0.018 |
| P1 | 0.817 | 0.842 | 0.986 | 0.735 | 1 | 26 | – |
| P2 | 0.886 | 0.899 [0.849, 0.942] | 1.000 | 0.816 | 0 | 18 | 0.892 ± 0.013 |
| P3 | 0.817 | 0.842 | 0.986 | 0.735 | 1 | 26 | – |
| M_raw | 0.941 | 0.918 [0.875, 0.954] | 0.872 | 0.969 | 14 | 3 | 0.929 ± 0.007 |
| M_P2 | 0.952 | 0.952 [0.917, 0.980] | 1.000 | 0.908 | 0 | 9 | 0.947 ± 0.006 |
| L zero-shot | 0.980 | 0.965 [0.936, 0.989] | 0.950 | 0.980 | 5 | 2 | – |
| L few-shot | 0.980 | 0.970 [0.942, 0.990] | 0.960 | 0.980 | 4 | 2 | – |

**Kolumny:**
- `f1_spam`: F1 na teście, **główna metryka**.
- `f1_ci_low` / `f1_ci_high`: przedział ufności 95%, czyli jak dokładnie znamy ten wynik. Dla LLM liczony z przebiegu 0.
- `precision_spam`: jak często alarm „spam” jest trafny. `recall_spam`: jaką część spamu model wyłapał.
- `fp`: fałszywe alarmy (ham oznaczony jako spam); `fn`: przepuszczone spamy.
- `macro_f1`, `accuracy`, `pr_auc`: metryki pomocnicze. PR-AUC dla LLM nie ma sensu, bo LLM daje tylko etykietę, bez prawdopodobieństwa.
- `val_f1_spam`: wynik na walidacji, na podstawie którego wybieraliśmy model lub prompt.
- `cv_f1_mean` / `cv_f1_std`: wynik z kroswalidacji z sekcji 3.
- Dla LLM dodatkowo: `f1_spam_std_runs` (rozrzut między 3 przebiegami, tu 0), `invalid_rate` (tu 0) i koszt jednego przebiegu (około $0.02).
- `train_seconds`, `inference_ms_per_message`: czasy. Dla LLM to czas zapytania podzielony przez liczbę wiadomości w paczce (około 40–45 ms), szczegóły w sekcji 9.

**Jak czytać:** LLM ma najwyższe F1, ale z innego powodu niż M_P2. LLM łapie prawie cały spam (recall 0.98, tylko 2 przepuszczone) kosztem 4–5 fałszywych alarmów. M_P2 nie robi żadnych fałszywych alarmów, ale przepuszcza 9 spamów. Dla LLM wynik walidacyjny (0.980) jest nieco wyższy od testowego (0.965–0.970); różnica mieści się w przedziale ufności.

---

## 6. Niepewność

**Co robi:** dla par modeli sprawdza, czy nowy jest naprawdę lepszy od starego (sparowany bootstrap i test McNemara na tych samych 776 wiadomościach).

**Jak czytać kolumny:**
- `delta_f1`: o ile nowy model jest lepszy.
- `ci_low` / `ci_high`: przedział tej różnicy. **Cały powyżej zera oznacza wiarygodną poprawę; obejmuje zero oznacza, że różnica może być przypadkowa.**
- `p_delta_le_0`: w jakim odsetku losowań nowy model nie był lepszy.
- `fixed` / `broken`: ile błędów nowy model naprawił, a ile nowych zrobił.
- `mcnemar_p`: poniżej 0.05 oznacza różnicę istotną statystycznie.

**Wyniki:**

| porównanie | delta_f1 | przedział | fixed / broken | mcnemar_p | wniosek |
|---|---|---|---|---|---|
| B1 → P2 | +0.057 | [+0.013, +0.104] | 11 / 2 | 0.023 | P2 naprawdę pomaga. **Wymagane przez regulamin.** |
| B1 → M_raw | +0.076 | [+0.011, +0.143] | 23 / 13 | 0.13 | F1 lepsze, ale M_raw dużo psuje (fałszywe alarmy). |
| B1 → M_P2 | +0.110 | [+0.056, +0.170] | 20 / 2 | 0.0001 | Wyraźnie lepszy. |
| P2 → M_P2 | +0.053 | [+0.013, +0.097] | 11 / 2 | 0.023 | M daje więcej niż samo przetwarzanie. |
| M_raw → M_P2 | +0.034 | [−0.009, +0.078] | 14 / 6 | 0.12 | Nie wiadomo, czy P2 pomaga modelowi M. |
| B1 → L zero-shot | +0.123 | [+0.060, +0.191] | 26 / 6 | 0.0005 | LLM wyraźnie lepszy od bazowego. |
| B1 → L few-shot | +0.128 | [+0.066, +0.194] | 26 / 5 | 0.0002 | j.w. |
| **M_P2 → L zero-shot** | +0.013 | **[−0.023, +0.049]** | 7 / 5 | 0.77 | **LLM nie jest istotnie lepszy od M_P2.** |
| **M_P2 → L few-shot** | +0.018 | **[−0.016, +0.054]** | 7 / 4 | 0.55 | j.w. |
| L zero-shot → L few-shot | +0.005 | [−0.011, +0.022] | 2 / 1 | 1.0 | Przykłady few-shot nic istotnego nie dają. |

**Najważniejszy wniosek:** LLM jest dużo lepszy od B1 i P2, ale **nie da się wykazać, że jest lepszy od naszego modelu M_P2**. Przedziały różnicy obejmują zero, a modele różnią się tylko na 11–12 wiadomościach, z których LLM wygrywa 7.

---

## 7. Podgrupy

**Co robi:** dzieli test na grupy według treści (czy jest link, czy jest numer telefonu, długość wiadomości) i liczy wyniki każdego modelu w każdej grupie.

**Na jakie pytanie odpowiada:** czy lepszy średni wynik modelu nie bierze się z tego, że w jakimś ważnym typie wiadomości model działa gorzej? To kryterium oceny: *„wyniki dla istotnych klas lub podgrup; brak poprawy średniej kosztem nieuzasadnionego pogorszenia kluczowych przypadków”*.

**Output:**
1. Tabela z `n` (liczba wiadomości w grupie), `n_spam` (liczba spamów w grupie) i recall każdego modelu w tej grupie. Patrzy tylko na spam.
2. Tabela z liczbą wszystkich błędów każdego modelu w każdej grupie, czyli przepuszczone spamy plus fałszywe alarmy.

**Recall na spamie (fragment):**

| podgrupa | n_spam | B1 | P2 | M_raw | M_P2 | L zero-shot | L few-shot |
|---|---|---|---|---|---|---|---|
| z numerem | 74 | 0.81 | 0.95 | 0.99 | 0.97 | 1.00 | 1.00 |
| bez numeru | 24 | 0.50 | 0.42 | 0.92 | 0.71 | 0.92 | 0.92 |

**Liczba błędów (fragment):**

| podgrupa | B1 | P2 | M_raw | M_P2 | L zero-shot | L few-shot |
|---|---|---|---|---|---|---|
| bez numeru | 13 | 14 | 16 | 7 | 7 | 6 |
| z numerem | 14 | 4 | 1 | 2 | 0 | 0 |
| krótkie (≤50 znaków) | 1 | 0 | 8 | 1 | 3 | 3 |

**Jak czytać:**
- P2 poprawia wynik tylko na spamie z numerem (0.81 → 0.95). Na spamie bez numeru jest lekko gorsze od B1 (0.50 → 0.42, czyli 2 wiadomości). To trzeba uczciwie wykazać w raporcie;
- najtrudniejszy dla wszystkich jest spam bez numeru. LLM i M_raw radzą sobie z nim najlepiej (recall 0.92), ale oba robią tam fałszywe alarmy;
- druga tabelka pokazuje to, czego nie widać w recall. M_raw ma recall 1.0 na krótkich wiadomościach, ale robi na nich 8 fałszywych alarmów; LLM robi tam 3;
- przy grupach z małym `n_spam` (np. 3 krótkie spamy) wyniki są bardzo niepewne, bo jedna wiadomość zmienia recall o 0.33.

---

## 8. Błędy

**Co robi:** wybiera wszystkie wiadomości testowe, na których pomylił się choć jeden z głównych modeli (B1, P2, M_raw, M_P2, L zero-shot, L few-shot).

**Output:**
1. Linijka: **50 wiadomości** z błędem, **0** mylą wszystkie modele.
2. Tabela „kto się myli”: ile wiadomości myli dany zestaw modeli. Najważniejsze grupy:
   - 13 hamów myli tylko M_raw (jego fałszywe alarmy);
   - 10 spamów myli tylko B1, a 9 B1 i P2 razem;
   - 3 hamy mylą oba warianty LLM, 2 tylko L zero-shot i 1 tylko L few-shot (fałszywe alarmy LLM);
   - 1 spam myli B1, P2, M_P2 i oba LLM, a 1 spam M_P2 i oba LLM.
3. Pełna lista tych 50 wiadomości: tekst, prawdziwa etykieta, odpowiedź każdego modelu i `M_p_spam`, czyli pewność M_P2 (0 = na pewno ham, 1 = na pewno spam).

**Jak czytać:** LLM myli się na innych wiadomościach niż modele klasyczne. Spamy, których nie wykrył żaden model klasyczny (np. „Hi its LUCY…”, „Burger King…”), LLM przeważnie wykrywa. Jego błędy to głównie fałszywe alarmy na normalnych wiadomościach.

### 8.1 Analiza błędów

Ręcznie opisane 13 przykładów z przyczynami (regulamin wymaga co najmniej 10). Główne wzorce:
- spam napisany jak prywatna wiadomość („Hi its LUCY…”);
- reklama bez numeru i bez wezwania do działania;
- numer sklejony z tekstem („08704439680Ts&Cs”), którego P2 nie wykrywa;
- wątpliwe etykiety (np. dowcip o kradzieży toalety oznaczony jako spam);
- fałszywe alarmy M_raw na wiadomościach o pieniądzach lub loterii.

Wiersze 14–18 opisują błędy LLM; razem z wierszami 4–5 obejmują wszystkie 8 jego błędów:
- 3 prywatne wiadomości o treści seksualnej, oznaczone jako spam przez oba tryby LLM, choć wszystkie modele klasyczne mówią ham;
- łańcuszek „wyślij do znajomych” (tylko few-shot), powiadomienie operatora o dzwonku i wiadomość z groźbą o pieniądze (tylko zero-shot);
- 2 przepuszczone spamy to wiadomości z wątpliwą etykietą (wiersze 4–5).

Wniosek: LLM stosuje ogólne wyobrażenie o spamie (treści dla dorosłych, „prześlij dalej”, komunikaty usługowe), a modele trenowane nauczyły się etykietowania tego zbioru, w którym takie wiadomości od znajomych są hamem.

---

## 9. Czas i koszt

**Output:** linijka z podsumowaniem LLM i tabela czasów.

- *„LLM (validation + test): 12 runs | 9312 classified messages | 99 API requests (mean 3.8 s each) | tokens: 423916 | estimated cost: $0.2223”*. 12 przebiegów × 776 wiadomości (6 na walidacji, 6 na teście) daje 9312 sklasyfikowanych wiadomości. Wysłano je w 99 zapytaniach: 8 paczek na przebieg plus 3 pojedyncze ponowienia wiadomości, których etykiety nie dało się odczytać. Jedno zapytanie trwało średnio 3.8 s. Cały eksperyment LLM kosztował około **$0.22** według cen z configu ($0.25 / $1.50 za milion tokenów wejściowych / wyjściowych).

| model | trening | czas na wiadomość | koszt API |
|---|---|---|---|
| B1, P1–P3 | 0.1–0.4 s | 0.03–0.07 ms | 0 |
| M_raw, M_P2 | około 31 s (głównie embeddingi train+val) | około 10 ms | 0 |
| L zero-shot / few-shot | brak | około 41 ms / 45 ms | około $0.018–0.019 za 776 wiadomości |

**Jak liczony jest czas LLM:** jedno zapytanie zawiera do 100 wiadomości, więc `inference_ms_per_message` to czas zapytania podzielony przez liczbę wiadomości w paczce. Wartość nie obejmuje czekania na limit zapytań na minutę, który w praktyce najbardziej wydłuża przebieg. Czasy pochodzą z logów zapisanych podczas uruchomienia z LLM.

**Jak czytać (pytanie raportu „czy mocniejszy model i LLM uzasadniają swój koszt?”):**
- M_P2 w porównaniu z B1: +0.110 F1 za około 30 s liczenia embeddingów i 10 ms na wiadomość, bez opłat. **Opłaca się.**
- LLM w porównaniu z M_P2: +0.013–0.018 F1, **różnica nieistotna** (sekcja 6), za opłatę API (około $0.02 za 776 wiadomości), zależność od zewnętrznej usługi i limitów oraz około 4 razy dłuższy czas na wiadomość niż M. Kosztowo LLM jest tani, ale nie daje wykazalnej poprawy względem M_P2 i ma ryzyko kontaminacji (sekcja 10).

---

## 10. Kontakt modeli z benchmarkiem

**Tekst:** zbiór jest publiczny od 2011 roku, więc MiniLM i LLM mogły go widzieć podczas treningu, co może zawyżać ich wyniki. TF-IDF uczy się od zera, więc go to nie dotyczy. Omówienie jest wymagane przez regulamin.

**Test zapamiętania:** LLM dostał pierwszą połowę 40 wiadomości testowych (35 ham, 5 spam) i miał dokończyć resztę. Podobieństwo 0 oznacza zupełnie inny tekst, 1 identyczny.

**Output:**
- średnie podobieństwo: ham 0.34, spam 0.39;
- dokończeń z podobieństwem ≥ 0.8: **1 z 40**;
- 5 najbardziej podobnych przykładów.

**Jak czytać:**
- większość dokończeń jest odległa od oryginału, więc model nie odtwarza masowo tych wiadomości z pamięci;
- najwyższy wynik (0.87) to popularny łańcuszek („A swt thought: Nver get tired of doing little things…”), który krąży w internecie poza tym zbiorem, więc to słaby dowód;
- **ważny sygnał:** dla spamu „We know someone who you know that fancies you.” model dokończył *„Call 09058097218 to find out who.”*, czyli **dokładny 11-cyfrowy numer z oryginału**. Takiego numeru nie da się zgadnąć, więc model najpewniej widział tę wiadomość podczas treningu (podobieństwo 0.76, bo uciął końcówkę „POBox 6, LS15HB 150p”);
- wniosek do raportu: są oznaki, że LLM zna część zbioru, co może zawyżać jego wynik, zwłaszcza na spamie. Niskie podobieństwo pozostałych przykładów nie dowodzi, że ich nie widział.

---

## 11. Podsumowanie

Bez kodu. Zawiera robocze tabele wyników, szkic odpowiedzi na 4 pytania raportu i ograniczenia.

Wyniki LLM są już wpisane (bez TODO):
- w tabeli: L zero-shot: val 0.980, test 0.965 [0.936, 0.989], precision 0.950, recall 0.980; L few-shot: val 0.980, test 0.970 [0.942, 0.990], precision 0.960, recall 0.980; odchylenie między przebiegami 0;
- w „czy mocniejszy model się opłaca?”: LLM jest lepszy od B1 (+0.12, istotnie), ale nie od M_P2 (+0.013/+0.018, przedział obejmuje zero), a few-shot nie poprawia istotnie zero-shot. Koszt to około $0.023–0.025 za 1000 wiadomości i 40–45 ms na wiadomość;
- w „jakie błędy zostają”: LLM wykrywa spam, którego nie łapią modele klasyczne, ale fałszywie alarmuje na prywatnych wiadomościach o treści seksualnej, łańcuszkach i komunikatach automatycznych;
- w ograniczeniach: sygnał zapamiętania z sekcji 10 (dokładny numer telefonu) oraz to, że LLM klasyfikował po 100 wiadomości w jednym zapytaniu, czego nie porównano z klasyfikacją pojedynczych wiadomości.

Szkic odpowiedzi na pytania raportu:
1. **Które przekształcenia pomagają?** P2 tak (+0.057, istotnie). P1 i P3 nie zmieniają wyniku.
2. **Czy poprawa jest stabilna?** Tak: P2 i M_P2 wygrywają z B1 we wszystkich 5 foldach, a przedziały różnicy są powyżej zera. LLM daje identyczne odpowiedzi we wszystkich 3 przebiegach.
3. **Czy mocniejszy model i LLM uzasadniają swój koszt?** M tak. LLM jest najlepszy liczbowo, ale jego przewaga nad M_P2 jest nieistotna statystycznie i może być zawyżona przez kontaminację.
4. **Jakie błędy zostają?** Modele klasyczne przepuszczają spam w stylu prywatnej wiadomości i bez numeru; LLM wyłapuje go, ale fałszywie alarmuje na części normalnych wiadomości (szczegóły w sekcji 8).
