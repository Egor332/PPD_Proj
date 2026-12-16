# Milestone 4: przewodnik po notebooku

Opis każdej sekcji notebooka [`milestone4.ipynb`](milestone4.ipynb): co robi, co wyświetla i jak to czytać. Liczby pochodzą z ostatniego uruchomienia. Części z LLM pokazują tylko komunikat o pominięciu, dopóki nie ma klucza API.

---

## Przygotowanie (komórka bez numeru)

**Co robi:** importuje kod, wczytuje dane i ustawia stałe (seed 42, 10 000 losowań bootstrapu, próg 0.5).

**Output:** tabela liczebności klas w train, val, train+val, test i całości oraz linijka o sprzęcie.

**Jak czytać:** to kontrola, że dane się zgadzają: w teście 678 ham i 98 spam, czyli około 13% spamu. Informacja o sprzęcie (Intel i7-8550U, 8 rdzeni, Python 3.12) jest wymagana w raporcie przy czasach.

---

## 1. Konfiguracje z wcześniejszych milestone'ów

**Co robi:** wpisuje do zmiennych ustawienia wybrane w M2/M3: P2 oraz M_raw i M_P2 z ich parametrami. Wczytuje z dysku ich F1 z walidacji i liczy embeddingi MiniLM.

**Output:** brak. Opis konfiguracji jest w markdownowej tabelce nad kodem.

---

## 2. Predykcje testowe modeli klasycznych

**Co robi:** trenuje B0, B1, P1–P3, M_raw i M_P2 na train+val i zapisuje ich odpowiedzi dla 776 wiadomości testowych.

**Output:** jedna linijka z informacją, gdzie zapisano predykcje.

**Jak czytać:** to tylko potwierdzenie. Metryki tych modeli są w sekcji 5.

---

## 3. Stabilność: kroswalidacja 5-fold

**Co robi:** dzieli wszystkie 5171 wiadomości na 5 części. Pięć razy trenuje B1, P2, M_raw i M_P2 na 4 częściach i testuje na piątej. Bliskie duplikaty zawsze trafiają do tej samej części.

**Output:**
1. Linijka o grupach: *„5171 records in 5089 groups; 72 groups contain 154 related records”*. Znaczy to, że 154 wiadomości ma bliskiego „bliźniaka” i takie pary trzymamy razem, żeby nie było przecieku.
2. **Tabela podsumowania**, najważniejsze kolumny:
   - `f1_spam_mean` / `f1_spam_std`: średnie F1 z 5 foldów i jego rozrzut. B1: 0.844 ± 0.018, P2: 0.892 ± 0.013, M_P2: 0.947 ± 0.006.
   - `delta_f1_mean`: o ile średnio model jest lepszy od B1 w tym samym foldzie.
   - `folds_better` / `folds_worse`: w ilu foldach był lepszy lub gorszy od B1. P2, M_raw i M_P2 mają 5/0.
3. **Tabela F1 po foldach:** wynik każdego modelu w każdym z 5 podziałów.
4. **Wykres pudełkowy:** to samo w formie graficznej.

**Jak czytać:** jeśli model wygrywa z B1 we wszystkich 5 foldach, a odchylenie jest małe, poprawa jest stabilna i nie wynika z jednego szczęśliwego podziału. To odpowiedź na pytanie raportu „czy poprawa jest stabilna?”. Mniejsze `std` oznacza bardziej przewidywalny model, a M_P2 jest najstabilniejszy.

---

## 4. LLM

**Komórka konfiguracji.** Wypisuje dostawcę, model i parametry (`gpt-4o-mini`, temperature 0, max_tokens 5, seed 42), czy jest klucz API, reguły parsowania odpowiedzi oraz treść trzech promptów. To dokumentacja wymagana przez regulamin: dokładny model, prompt, parametry i reguły parsowania.

**Komórka przykładów few-shot.** Pokazuje 8 przykładów (4 ham, 4 spam) z train, które LLM zobaczy przed każdą wiadomością. Linijka *„Few-shot examples with a … duplicate in val/test: 0”* potwierdza, że żaden przykład nie jest kopią wiadomości, na której potem oceniamy, czyli nie ma przecieku.

### 4.1 Wybór promptu na walidacji

Po przebiegu z kluczem pokaże tabelę 6 wierszy (3 prompty × zero-shot/few-shot) z F1, precision, recall, liczbą złych odpowiedzi (`invalid_responses`), błędami API, tokenami, kosztem i opóźnieniem. Pod nią będzie linijka *„Selected prompts”*, czyli najlepszy prompt dla każdego trybu, oraz F1 modeli B1, P2 i M na tych samych wiadomościach dla porównania. Bez klucza wyświetla tylko komunikat o pominięciu.

### 4.2 Test

Pokaże:
- tabelę 6 przebiegów (2 tryby × 3 powtórzenia) z metrykami;
- tabelę ze średnią i odchyleniem F1 dla każdego trybu;
- kolumnę `identical_answers_across_runs`, czyli odsetek wiadomości, na które LLM we wszystkich 3 przebiegach odpowiedział tak samo. Wartość 1.0 oznacza pełną powtarzalność.

Małe odchylenie i zgodność bliska 1 znaczą, że LLM jest przewidywalny. `invalid_responses` > 0 znaczy, że model czasem nie odpowiadał w wymaganym formacie, a takie odpowiedzi liczą się jako błędy.

---

## 5. Tabela wyników

**Co robi:** zbiera wszystkie modele w jednej tabeli. To robocza tabela wyników do raportu.

**Najważniejsze kolumny:**
- `f1_spam`: F1 na teście, **główna metryka**. B1 0.842, P2 0.899, M_raw 0.918, M_P2 0.952.
- `f1_ci_low` / `f1_ci_high`: przedział ufności 95%, czyli jak dokładnie znamy ten wynik. Dla M_P2 to 0.917–0.980.
- `precision_spam`: jak często alarm „spam” jest trafny.
- `recall_spam`: jaką część spamu model wyłapał.
- `fp`: fałszywe alarmy (ham oznaczony jako spam); `fn`: przepuszczone spamy.
- `macro_f1`, `accuracy`, `pr_auc`: metryki pomocnicze.
- `train_seconds`, `inference_ms_per_message`: czas treningu i czas na jedną wiadomość.
- `val_f1_spam`: wynik na walidacji, na podstawie którego wybieraliśmy model.
- `cv_f1_mean` / `cv_f1_std`: wynik z kroswalidacji z sekcji 3.
- Dla LLM dodatkowo: `f1_spam_std_runs` (rozrzut między 3 przebiegami), `invalid_rate` i koszt jednego przebiegu.

**Jak czytać:** porównuj przede wszystkim `f1_spam`, a potem patrz, skąd bierze się różnica, czyli na `fp` i `fn`. Na przykład M_raw ma wysokie F1, ale 14 fałszywych alarmów, a M_P2 ma 0 alarmów i 9 przepuszczonych spamów. Jeśli `val_f1_spam`, `f1_spam` i `cv_f1_mean` są do siebie zbliżone, wynik jest wiarygodny i nie ma przeuczenia na walidacji.

---

## 6. Niepewność

**Co robi:** dla par modeli sprawdza, czy nowy jest naprawdę lepszy od starego.

**Output:** tabela; jeden wiersz to jedno porównanie `base` → `new`.

**Jak czytać:**
- `delta_f1`: o ile nowy model jest lepszy.
- `ci_low` / `ci_high`: przedział tej różnicy. **Cały powyżej zera oznacza wiarygodną poprawę; obejmuje zero oznacza, że różnica może być przypadkowa.**
- `p_delta_le_0`: w jakim odsetku losowań nowy model nie był lepszy. Im bliżej 0, tym lepiej.
- `fixed` / `broken`: ile błędów nowy model naprawił, a ile nowych zrobił.
- `mcnemar_p`: poniżej 0.05 oznacza różnicę istotną statystycznie.

**Obecne wyniki:**
- B1 → P2: +0.057, przedział [+0.013, +0.104], p = 0.023. Przetwarzanie P2 naprawdę pomaga. **To porównanie wymaga regulamin.**
- B1 → M_P2: +0.110, przedział [+0.056, +0.170]. Duża i pewna poprawa.
- P2 → M_P2: +0.053. Model M daje więcej niż samo przetwarzanie.
- M_raw → M_P2: przedział [−0.009, +0.078] obejmuje zero, więc nie możemy twierdzić, że P2 pomaga też modelowi M.

Po przebiegu LLM dojdą porównania z LLM. Odpowiedzą, czy LLM jest lepszy od B1 i od M_P2, oraz czy few-shot jest lepszy od zero-shot.

---

## 7. Podgrupy

**Co robi:** dzieli test na grupy według treści i liczy wyniki w każdej grupie: czy jest link, czy jest numer telefonu, długość wiadomości.

**Output:**
1. Tabela z `n` (liczba wiadomości w grupie), `n_spam` (liczba spamów w grupie) i recall każdego modelu w tej grupie.
2. Tabela z liczbą błędów każdego modelu w każdej grupie.

**Jak czytać:** sprawdzamy, czy poprawa średniej nie odbywa się kosztem ważnej grupy. Wyniki:
- spam z numerem telefonu (74 wiadomości): P2 podnosi recall z 0.81 do 0.95, i to jest główne źródło jego poprawy;
- spam bez numeru (24 wiadomości): P2 ma recall 0.42, a B1 0.50. To 2 wiadomości, ale warto o tym uczciwie wspomnieć w raporcie;
- **przy grupach z małym `n_spam` (np. 3) wyniki są bardzo niepewne**, bo jedna wiadomość zmienia recall o 0.33.

---

## 8. Błędy

**Co robi:** wybiera wszystkie wiadomości testowe, na których pomylił się choć jeden model.

**Output:**
1. Linijka: 44 wiadomości z błędem, z czego 3 mylą wszystkie modele.
2. Tabela „kto się myli”: ile wiadomości myli dany zestaw modeli. Przykład: 13 hamów myli tylko M_raw, czyli jego fałszywe alarmy.
3. Pełna lista tych 44 wiadomości: tekst, prawdziwa etykieta, odpowiedź każdego modelu i `M_p_spam`, czyli jak bardzo M_P2 był pewny, że to spam (0 = na pewno ham, 1 = na pewno spam).

### 8.1 Analiza błędów

Ręcznie opisane 13 przykładów z przyczynami. Regulamin wymaga co najmniej 10. Główne wzorce:
- spam napisany jak prywatna wiadomość („Hi its LUCY…”);
- reklama bez numeru i bez wezwania do działania;
- numer sklejony z tekstem („08704439680Ts&Cs”), którego P2 nie wykrywa;
- wątpliwe etykiety (np. dowcip o kradzieży toalety oznaczony jako spam);
- fałszywe alarmy M_raw na wiadomościach o pieniądzach lub loterii.

Po przebiegu LLM dojdą kolumny z odpowiedziami LLM i warto dopisać, gdzie LLM się myli inaczej niż reszta.

---

## 9. Czas i koszt

**Output:** tabela z czasem treningu, ms na wiadomość i kosztem API dla każdego modelu. Po przebiegu LLM pojawi się też linijka z łączną liczbą zapytań, tokenów i kosztem.

**Jak czytać:**
- TF-IDF: trening około 0.1–0.3 s, poniżej 0.1 ms na wiadomość.
- M: około 45 s na policzenie embeddingów dla train+val i około 16 ms na wiadomość. Wolniejszy, ale wciąż tani i bez kosztów API.
- LLM: opóźnienie liczone w setkach ms na zapytanie plus koszt w USD.

Odpowiadamy tu na pytanie raportu „czy mocniejszy model i LLM uzasadniają swój koszt?”. Zestawiamy poprawę F1 z sekcji 6 z kosztem z tej tabeli.

---

## 10. Kontakt modeli z benchmarkiem

**Tekst:** zbiór jest publiczny od 2011 roku, więc MiniLM i LLM mogły go widzieć podczas treningu, co może zawyżać ich wyniki. TF-IDF uczy się od zera, więc go to nie dotyczy. Omówienie jest wymagane przez regulamin.

**Test (po dodaniu klucza):** LLM dostaje pierwszą połowę 40 wiadomości z testu i ma dokończyć resztę. Output to statystyki podobieństwa (0 = zupełnie inny tekst, 1 = identyczny), liczba dokończeń z podobieństwem ≥ 0.8 i 5 najbardziej podobnych przykładów.

**Jak czytać:** wiele dokończeń z podobieństwem ≥ 0.8 znaczy, że model prawdopodobnie zna te wiadomości na pamięć. Niskie podobieństwo nie dowodzi, że ich nie widział.

---

## 11. Podsumowanie

Bez kodu. Zawiera robocze tabele wyników, szkic odpowiedzi na 4 pytania raportu i ograniczenia:
1. Które przekształcenia pomagają? P2 tak, P1 i P3 nie zmieniają wyniku.
2. Czy poprawa jest stabilna? Tak: 5 z 5 foldów i przedziały powyżej zera.
3. Czy mocniejszy model się opłaca? Dla M tak.
4. Jakie błędy zostają? Opisane w sekcji 8.1.

Miejsca dotyczące LLM są oznaczone **TODO** i zostaną uzupełnione po przebiegu z kluczem API.
