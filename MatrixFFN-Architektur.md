# MatrixFFN: Architektur

> Grundlage ist der Code-Stand in deinem OneDrive (`C# local für GitHub/MatrixFFN`):
> `FFN` 1.0.20 (07.10.24), `FFN_ILGPU` 1.0.9 (05.10.24), `FFN_Window` 1.0.17 (11.10.24),
> `Matrix` 1.1.9, `DataNet` 1.0.12, `Pattern` 1.0.11.
> Nicht im Detail gelesen: `MatrixILGPU.cs`, `DataNetILGPU.cs`, `CanvasChart.cs`, `CanvasTopic.cs`, `StopWatch.cs` (siehe Abschnitt 12).
>
> **Update 19.12.26:** Abschnitte 1–13 beschreiben den Stand von Oktober 2024 und bleiben so stehen. Den Stand von Paket 1.6.5 (`43f5f3f`) mit drei Matrix-Klassen, drei Netzen, drei Fenstern und dem Zustand jedes Befunds beschreibt **Abschnitt 14**; Nachträge bis Paket 1.7.3 (`PredictBlock`, `FitBlock`) stehen in 14.3 bis 14.5. **Update 19.12.26:** Paket 1.7.4 (A7 behoben, Blockgröße in den Fenstern) am Ende von 14.5.

---

## 1. Überblick

MatrixFFN ist ein klassisches Feed-Forward-Netz mit Sigmoid-Aktivierung und beliebig vielen Hidden-Layern, komplett in C# ohne ML-Framework geschrieben. Die gesamte Mathematik läuft über eine eigene `Matrix`-Klasse. Dazu gehören:

- eine **automatische Datennormalisierung** (`DataNet` / `Pattern`), die auch die Lernraten je Feature ableitet,
- eine **WPF-Oberfläche** (`FFN_Window`) zum Definieren, Trainieren, Speichern und Visualisieren von Netzen,
- ein **GPU-Zwilling** (`FFN_ILGPU`), der die gleiche Logik über ILGPU-Kernels rechnet,
- **Excel-Import** der Trainingsdaten über `NPOIexcel` aus deinem NPOIwrap.

```mermaid
flowchart LR
    subgraph UI["WPF-Oberfläche"]
        W[FFN_Window]
        CT[CanvasTopic<br/>Netzansicht]
        CC[CanvasChart ×2<br/>Werte + Fehler]
        W --> CT
        W --> CC
    end

    W -->|Fit / Fit_LocalData<br/>Predict / Save / Load| F[FFN]

    subgraph CPU["CPU-Pfad"]
        F --> M[Matrix]
        F --> DN["DataNet ×2<br/>(input / output)"]
        DN --> P[Pattern<br/>je Feature]
        F --> NP[NPOIexcel<br/>Excel-Import]
    end

    subgraph GPU["GPU-Pfad"]
        FI[FFN_ILGPU] --> MI[MatrixILGPU]
        FI --> DNI[DataNetILGPU]
        MI --> IL[(ILGPU<br/>Accelerator)]
    end

    X[MatIl<br/>Prototyp, ungenutzt]
```

`FFN_Window` arbeitet ausschließlich mit `FFN`. `FFN_ILGPU` ist eine eigenständige Bibliotheksklasse und hängt nicht an der Oberfläche.

---

## 2. Projektstruktur

| Datei | Rolle |
|---|---|
| `FFN.cs` | Das Netz (CPU): Aufbau, Predict, Train, Fit, Normalisierung, Speichern/Laden, Excel-Import |
| `FFN_ILGPU.cs` | Zwilling von `FFN`, rechnet über `MatrixILGPU` auf der GPU |
| `FFN_Window.xaml(.cs)` | WPF-Oberfläche: Topologie eingeben, Datensatz wählen, trainieren, Charts |
| `Tools/Matrix.cs` | Matrixrechnung (Falk-Schema), Sigmoid, Ableitung, Binär-I/O |
| `Tools/MatrixILGPU.cs` | Gleiche API als ILGPU-Kernels |
| `Tools/DataNet.cs` | Normalisierung einer ganzen Schicht (Liste von `Pattern`) |
| `Tools/DataNetILGPU.cs` | `DataNet`-Variante für den GPU-Pfad |
| `Tools/Pattern.cs` | Lineare Abbildung eines Features auf [0,25; 0,75], liefert die Lernrate je Feature |
| `Tools/CanvasChart.cs`, `CanvasTopic.cs`, `CanvasWindow.xaml(.cs)` | Zeichnen von Charts und Netztopologie |
| `Tools/StopWatch.cs`, `Message.cs` | Zeitmessung, Meldungsfenster |
| `MatIl.cs` | Früher ILGPU-Prototyp (eigener Namespace `Matrix2DimILGPU`, leerer Kernel) |
| `Testdaten_Parabel.xlsx` | Parabel-Datensatz als Excel-Version |
| `api/`, `_site/` | docfx-Dokumentation (generiert) |

---

## 3. Die Matrix-Konvention

Das ist der wichtigste Schlüssel zum Lesen des Codes, weil er von der üblichen Schreibweise abweicht.

- `Matrix(sizeX, sizeY)` speichert `data[posX, posY]`. **`sizeX` sind die Spalten, `sizeY` die Zeilen** (das sieht man an `ToString()`, das zeilenweise über `posY` ausgibt).
- `Matrix.Multiply(m1, m2)` verlangt `m1.sizeX == m2.sizeY` und liefert `[m2.sizeX, m1.sizeY]`. Mathematisch ist das das normale Produkt **m1 · m2**.
- `FromArray(x)` erzeugt `[n, 1]`: n Spalten, 1 Zeile, also einen **Zeilenvektor**.
- `FromArrayTranspose(x)` erzeugt `[1, n]`: einen **Spaltenvektor**.
- Das Suffix **`T`** in Feldnamen (`netLayersT`, `biasT`, `gradientT` …) bedeutet daher: **Spaltenvektor**.

Jede Operation gibt es in drei Formen:

| Form | Beispiel | Speicher |
|---|---|---|
| Instanzmethode, ändert die eigene Matrix | `m.AddMatrix(b)` | keine Allokation |
| statisch mit Rückgabe | `Matrix.Multiply(a, b)` | neue Matrix |
| statisch mit Ziel (`_Target` / 3. Parameter) | `Matrix.Multiply(a, b, target)` | keine Allokation, „best speed“ |

Im Trainingspfad wird konsequent die Ziel-Variante benutzt, damit der Garbage Collector nicht anspringt (Designziel laut README).

---

## 4. Netzaufbau

Die Topologie steht in `layersTopic`, z. B. `{ 2, 4, 1 }` (Input, Hidden…, Output). Im Folgenden ist **n_l** die Neuronenzahl von Schicht l und **L** der Index der Output-Schicht. Alle Matrizen werden **einmal im Konstruktor** angelegt; danach ändert sich keine Form mehr.

| Feld | Anzahl | Form (mathematisch, Zeilen × Spalten) | Inhalt |
|---|---|---|---|
| `weights[l]` | L | n_(l+1) × n_l | Gewichte, Start zufällig in [-1, 1] |
| `weightsT[l]` | L | n_l × n_(l+1) | transponierte Gewichte für die Fehlerrückführung |
| `deltaWeights[l]` | L | wie `weights` | Korrektur des letzten Schritts |
| `weightsLearnrates[l]` | L | wie `weights`, alle 1 | Hilfsmatrix zum Weiterreichen der Lernraten |
| `biasT[l]` | L+1 | n_l × 1 | Bias (`biasT[0]` wird nie benutzt) |
| `netLayersT[l]` | L+1 | n_l × 1 | Aktivierungen der Schicht |
| `netLayers[l]` | L+1 | 1 × n_l | dieselben Aktivierungen als Zeilenvektor |
| `layersErrorT[l]` | L+1 | n_l × 1 | Fehler je Neuron |
| `gradientT[l]` | L+1 | n_l × 1 | Gradient inkl. Lernraten |
| `learnRateT[l]` | L+1 | n_l × 1 | Lernrate je Neuron (Hidden: 0,1) |
| `learnRateTprev[l]` | L+1 | n_l × 1 | Lernrate, die aus der Vorschicht kommt |

---

## 5. Vorwärtsrechnung (`Predict`, Vorwärtsteil von `Train`)

```
a_0     = x                              (normalisiert, wenn normalizeData)
a_(l+1) = σ( W_l · a_l + b_(l+1) )       für l = 0 … L-1
y       = a_L                            (denormalisiert, wenn normalizeData)

σ(z) = 1 / (1 + e^(-z))
```

`Predict` legt dabei bei jedem Aufruf neue Matrizen an (`Matrix.Multiply` mit Rückgabe). `Train` schreibt dagegen in die vorbereiteten Felder (`netLayersT[l+1]`) und hält beide Lagen (`netLayers`/`netLayersT`) per `Transpose` synchron.

---

## 6. Training (`Train` / `Train_LocalData`)

Ein Trainingsschritt läuft für **ein** Musterpaar in drei Schleifen:

**1. Vorwärts** wie in Abschnitt 5.

**2. Fehler und Gradienten** von hinten nach vorne (l = L … 1):

```
e_L = t − a_L                             (Zielwert minus Ausgabe)
e_l = W_lᵀ · e_(l+1)                      für 0 < l < L
g_l = a_l ⊙ (1 − a_l) ⊙ e_l ⊙ η_l  [ ⊙ η'_l ]      (η' nur bei Normalisierung)
```

**3. Korrektur** (l = L … 1):

```
ΔW_(l-1) = g_l · a_(l-1)ᵀ                 (äußeres Produkt)
W_(l-1) += ΔW_(l-1) ;  weightsT neu transponieren
b_l     ⊙= g_l                            (siehe Befund H2)
```

Rückgabe ist `MS_Sum` des Output-Fehlers, also Σ e², die **Summe der quadrierten Fehler** (nicht die Wurzel, obwohl der Kommentar das sagt).

**Abweichung vom Lehrbuch-Backprop:** Zurückgereicht wird der Fehler `e`, nicht das Delta `g`. Die Ableitungen und Lernraten der höheren Schichten fließen also nicht in die unteren ein. Das ist die bekannte vereinfachte Form („hidden_errors = Wᵀ · output_errors“) und funktioniert für flache Netze ordentlich. Bei mehreren Hidden-Layern werden die Gradienten in den unteren Schichten aber zu groß im Verhältnis zum echten Gradienten. Die Reihenfolge stimmt: Erst werden alle Fehler berechnet, danach werden alle Gewichte geändert.

---

## 7. Normalisierung und Lernraten

### Pattern: ein Feature

`Pattern` bildet ein Feature linear von [min, max] auf **[0,25; 0,75]** ab. Der Rand zur Sigmoid-Sättigung bleibt frei, damit auch Ausreißer noch korrigiert werden können:

```
normiert = 0,25 + (x − min) / (max − min) · 0,5
```

Gespeichert werden außerdem `steps = (max − min) / kleinster Abstand zweier verschiedener Werte` und daraus `learnValue = 1 / steps`. Je feiner ein Feature aufgelöst ist, desto kleiner ist also seine Lernrate.

### DataNet: eine Schicht

`DataNet.DataNetInit(daten)` erzeugt für jede Spalte ein `Pattern` und liefert die `learnValue`s als Spaltenvektor zurück. Es gibt zwei Instanzen: `dNetInput` und `dNetOutput`.

### Wie die Lernraten im Netz landen (`FFN.DataNetInit`)

```
η_0   = learnValues der Input-Features      (learnRateT[0])
η_L   = learnValues der Output-Features     (learnRateT[L])
η_l   = 0,1 für Hidden-Layer                (Konstruktor)
η'_l  = Σ η_(l-1)   (jedes Element gleich)  (learnRateTprev[l] = weightsLearnrates · learnRateT[l-1])
```

**Beispiel Parabel** mit Topologie `{ 2, 4, 1 }`: x ∈ [-10, 10] in Einerschritten ergibt `steps = 20`, also η = 0,05 je Input. y ∈ [0, 100] ergibt `steps = 100`, also η = 0,01.
- Hidden-Layer: Faktor 0,1 · (0,05 + 0,05) = **0,01**
- Output-Layer: Faktor 0,01 · (4 · 0,1) = **0,004**

Die effektiven Lernraten sind damit klein und hängen von der Auflösung der Daten ab. Das erklärt, warum das Netz viele Epochen braucht.

`DataNetInit` läuft nur, solange `epochsNumber == 0` ist, also nur beim ersten `Fit`.

---

## 8. Epochen (`Fit` / `Fit_LocalData`)

- `Fit(inputs, outputs, epochen)` arbeitet mit übergebenen Arrays und normalisiert in jedem `Train`-Aufruf neu.
- `Fit_LocalData(epochen)` arbeitet mit den per `LoadDataFromExcel` geladenen Daten. `InitLocalData()` normalisiert sie **einmal vorab** in `localNetLayers0` / `localtargetT`, was schneller ist.
- In jeder Epoche werden die Muster zufällig ohne Zurücklegen gezogen (`drawPool`). Achtung: Befund H3.
- Danach wird `errorMedian = errorSum / epochen` in `listErrorAmount` / `listEpochs` geschrieben. Das ist die Kurve im Fehler-Chart.

---

## 9. Datenfluss in der Oberfläche

```mermaid
sequenceDiagram
    actor U as Nutzer
    participant W as FFN_Window
    participant F as FFN
    participant C as CanvasChart

    U->>W: Topologie eingeben, "Init"
    W->>F: new FFN(topicField, normalize: true, "FFN.network")
    alt Parabel
        U->>W: "Parabel"
        W->>W: 21 Paare: x = (k, k), y = k², k ∈ [-10, 10]
    else Excel
        U->>W: "Laden"
        W->>F: LoadDataFromExcel("", 0, useHeaders: false, 2, 1)
    end
    U->>W: "Train" (Epochen)
    W->>F: Fit(...) bzw. Fit_LocalData(...)   [Worker-Thread]
    W->>F: SaveData(fileName)
    W->>F: Predict(...) je Datenpunkt
    W->>C: Sollwerte + Vorhersage, Fehlerkurve
```

**Automatik-Training** (`AutomaticLoop`): Trainiert in Blöcken. Wird der Fehler schlechter, lädt die Schleife den letzten Stand neu, sonst speichert sie. Das ist eine einfache „Checkpoint/Rollback“-Strategie. Achtung: Befund H6.

**Threading:** Die UI-Werte, die der Worker braucht (Epochen, Checkboxen, Node-Nummern), werden in Felder gespiegelt (`textBoxInputEpochs`, `datasetCheckParable` …). UI-Updates laufen über `Dispatcher.Invoke` (`ForwardUi…`).

---

## 10. Speichern und Laden

`SaveData` / `LoadData` schreiben bzw. lesen einen eigenen **Binärstrom** (`BinaryWriter`) in fester Reihenfolge:

`biasT` → Dateiname → `deltaWeights` → `deltaWeightsT` → `dNetOutput` → `dNetInput` → `epochsNumber`, `errorMedian`, `errorSum` → `weights` → `weightsT` → `gradientT` → `learnRateT` → `netLayers` → `netLayersT` → `normalizeData` → `layersNo` → `layersTopic` → `layersErrorT` → `targetT` → Zeit-Strings → `workingTopic` → `listEpochs` → `listErrorAmount` → `adaptLernRate`, `adaptLernRateOld` → `fitText`

Jede Matrix speichert `sizeX`, `sizeY` und dann die Werte. Jedes `Pattern` speichert `wertReal`, `min`, `max`, `steps` und rechnet den Rest beim Laden neu.

**Nicht gespeichert** werden `weightsLearnrates` und `learnRateTprev` (siehe Befund M2). Gespeichert werden dagegen reine Zwischenstände (`deltaWeights`, `gradientT`, `layersErrorT`, `netLayers`), die zum Weiterrechnen nicht nötig sind.

Es gibt keine Format-Version im Header. Jede Änderung an der Reihenfolge macht alte `.network`-Dateien unlesbar.

---

## 11. CPU- und GPU-Pfad

`FFN_ILGPU` ist fast zeilengleich zu `FFN`, nur mit `MatrixILGPU` und `DataNetILGPU`. Jede Matrixoperation wird nach dem Muster aus der README auf die GPU gebracht:

1. `Action<Index2D, ArrayView2D<…>, …>`-Feld deklarieren
2. im Konstruktor per `accelerator.LoadAutoGroupedStreamKernel(...)` laden
3. die Schleife als Kernel schreiben: Die Position (`index.X`, `index.Y`) ersetzt die `for`-Schleifen
4. in der ursprünglichen Methode die `Action` aufrufen, `Synchronize()`, Ergebnis zurückholen

**Architektur-Konsequenz:** Laut README-Beispiel legt jede Operation eine neue `MatrixILGPU` an, synchronisiert und kopiert das Ergebnis per `GetAsArray2D()` **zurück auf die CPU**. Ein Trainingsschritt besteht aus vielen kleinen Operationen. Bei kleinen Netzen kostet dieser Hin- und Rücktransport deutlich mehr als die Rechnung selbst, deshalb ist die GPU-Version dort voraussichtlich langsamer als die CPU-Version. Ein echter Gewinn entsteht erst, wenn die Daten zwischen den Operationen auf der GPU bleiben und größere Blöcke (Batches statt einzelner Muster) gerechnet werden.

Unterschiede zwischen den Zwillingen, die über die Typen hinausgehen:

| Stelle | `FFN` | `FFN_ILGPU` |
|---|---|---|
| Bias in `Predict` | `biasT[pos + 1]` | `biasT[pos]` (Befund H5) |
| Datenprüfung in `Fit` / `DataNetInit` | `==` | `!=` (Befund H4) |
| `deltaWeights` in `Train` | Ziel-Variante | neue Matrix je Schritt |
| `LoadDataFromExcel` | gibt `bool` zurück, MessageBox bei Abbruch | `void`, liest Header immer |
| `Predict_LocalData`, `ToString`, `Print` | vorhanden | fehlt |

`MatIl.cs` ist ein früher Prototyp (`float`, eigener `Context` je Instanz, leerer Multiplikations-Kernel). Er wird von keiner anderen Klasse benutzt.

---

## 12. Befunde

Gefunden beim Lesen des Codes, nicht durch Ausführen. Zeilennummern beziehen sich auf den aktuellen Stand.

### Hoch: beeinflusst das Lernergebnis oder bricht ab

| # | Ort | Problem | Vorschlag |
|---|---|---|---|
| H1 | `FFN.Train_LocalData` (Z. 863 / 901) | `netLayers[0]` wird nie gesetzt (die Zeile ist auskommentiert), nur `netLayersT[0]`. Die Korrektur der ersten Gewichtsmatrix rechnet daher mit Nullen (neues Netz) oder mit einem veralteten Muster (nach `Train` oder `LoadData`). **Mit Excel-Daten lernt die erste Schicht praktisch nicht.** | nach Z. 863: `netLayers[ 0 ] = localNetLayers0[ sampleN ];` (nur Referenz, keine Allokation) |
| H2 | `FFN.Train` Z. 831, `Train_LocalData` Z. 906 (ebenso in `FFN_ILGPU`) | Bias wird **multipliziert** (`biasT[pos].MultiplySameSize(gradientT[pos])`). Da g klein ist, fällt der Bias nach wenigen Schritten auf ≈ 0, das Netz rechnet faktisch ohne Bias. Dein Kommentar „Multiply/Add ?“ trifft genau das. | `biasT[ pos ].AddMatrix( gradientT[ pos ] );` |
| H3 | `FFN.Fit` Z. 960, `Fit_LocalData` Z. 1030 | Die `for`-Schleife läuft bis `drawPool.Count`, während `RemoveAt` die Liste verkürzt. Pro Epoche wird so nur **die Hälfte der Muster** trainiert (Parabel: 11 von 21). | `while ( drawPool.Count > 0 ) { … }` |
| H4 | `FFN_ILGPU` Z. 849/851, 920/922, 989/991 | Datenprüfung invertiert (`okData &= ( … != … )`). Bei **passenden** Daten wird `ArgumentException` geworfen. `Fit`, `Fit_LocalData` und `DataNetInit` sind damit unbenutzbar. | `!=` → `==` wie in `FFN` |
| H5 | `FFN_ILGPU.Predict` Z. 661 | `biasT[ pos ]` statt `biasT[ pos + 1 ]`. Sobald zwei benachbarte Schichten verschieden groß sind, wirft `AddMatrix` eine Exception, sonst wird der falsche Bias addiert. | `biasT[ pos + 1 ]` |
| H6 | `FFN_Window._ButtonAutomaticTraining_Click` | `autoLoopTask = new Task(...)` wird nie gestartet. Das **Automatik-Training läuft nicht**. | `autoLoopTask = Task.Run( () => { … } );` |

### Mittel: falsche Werte oder Absturz in bestimmten Abläufen

| # | Ort | Problem | Vorschlag |
|---|---|---|---|
| M1 | `FFN.LoadData` Z. 516–517 | `errorMedian` und `errorSum` werden als `double` geschrieben, aber mit `ReadInt64()` gelesen. Nach dem Laden stehen Unsinnswerte drin (nur Anzeige betroffen). | `reader.ReadDouble()` |
| M2 | `SaveData` / `LoadData`, Konstruktor `FFN(string)` | `learnRateTprev` und `weightsLearnrates` werden nicht gespeichert, und `DataNetInit` läuft nach dem Laden nicht mehr (`epochsNumber > 0`). **Nach dem Laden trainiert das Netz mit anderen Lernraten** als vorher (Startwert 0,1 statt der berechneten). Mit dem Konstruktor `FFN(string)` sind die Felder sogar zu kurz, dann gibt es beim Training eine `IndexOutOfRangeException`. | beide Felder mitspeichern oder nach `LoadData` aus `learnRateT` neu berechnen |
| M3 | `FFN_Window._ButtonTrain_Click` | Der Worker-Thread ruft `_ButtonPredict_Click` direkt auf, das die Charts aktualisiert. Wenn `CanvasChart` nicht selbst über den Dispatcher geht, gibt das eine Cross-Thread-`InvalidOperationException`. | `ForwardUiPredictNow();` (gibt es schon, `AutomaticLoop` nutzt es) |
| M4 | `FFN_Window`: `_TextBoxInputEpochs_TextChanged`, `_TextBoxShowIn/Out_TextChanged` | `int.Parse` auf leeren Text, sobald jemand die Box leert, führt zu einer `FormatException`, die die App beendet. Die Regex im `PreviewTextInput` verhindert nur falsche Zeichen, nicht das Löschen. | `int.TryParse(...)` und bei Fehler den alten Wert behalten |
| M5 | `FFN.SetLearningRate` | `Matrix.MultiplyScalar(weightsLearnrates[pos], …, learnRateTprev[pos+1])` schreibt eine n_l × n_(l+1)-Matrix in einen n_(l+1) × 1-Vektor. Der Größencheck wirft immer, sobald die Vorschicht mehr als ein Neuron hat. Die Methode wird derzeit nicht aufgerufen. | `learnRateTprev[pos+1]` direkt mit `target` füllen bzw. den Faktor auf die bestehenden Werte anwenden |
| M6 | `DataNet.DataNetInit` | Den kleinsten Abstand sucht die Methode über alle Paare (O(n²)): bei 10 000 Zeilen sind das 100 Mio. Vergleiche. Hat ein Feature nur einen Wert, wirft `.Min()` auf einer leeren Folge eine `InvalidOperationException`. | Werte sortieren und benachbarte Differenzen nehmen (O(n log n)), konstantes Feature abfangen |

### Niedrig: Aufräumen

| # | Ort | Problem | Vorschlag |
|---|---|---|---|
| N1 | `FFN.SaveData` | `File.OpenWrite` kürzt eine vorhandene Datei nicht. Ist die neue Datei kürzer, bleibt alter Rest am Ende stehen. Beim Lesen ist das harmlos, aber unsauber. | `File.Create(fileName)` |
| N2 | `Matrix.MS_Sum` | Kommentar sagt „Wurzel“, zurück kommt die Quadratsumme (`sqrtsum` bleibt ungenutzt). `MS_Sum(Matrix, double sum)` verliert das Ergebnis, weil `sum` kein `out` ist. | Kommentar anpassen, Overload auf `out double` umstellen oder entfernen |
| N3 | `FFN_Window._ButtonDatasetLoad_Click` | Excel-Import fest mit `useHeaders: false, 2 Inputs, 1 Output`. Die README beschreibt die Erkennung über die Header „input/output“. | Header-Variante nutzen oder die Zahlen aus der Topologie nehmen |
| N4 | `FFN.Predict`, `Train` | `Predict` (und in `Train` `FromArray`/`FromArrayTranspose`) allokieren bei jedem Aufruf, entgegen dem GC-Ziel aus der README. | vorbereitete Felder wie in `Train_LocalData` nutzen |
| N5 | `Fit` / `Fit_LocalData` | `errorMedian` ist der Fehler **pro Epoche** (Summe über alle Muster), nicht pro Muster. Die Zeile „medium error / epochs“ teilt ein zweites Mal. | durch Musterzahl teilen, Beschriftung anpassen |
| N6 | `MatIl.cs` | ungenutzter Prototyp | in einen `Experiments`-Ordner verschieben oder löschen. **Update 17.12.26:** umbenannt in `MatIl.cs.md` (Marc: „MatIl soll eine reine Textdatei werden“), wird nicht mehr gebaut, Paket 1.5.4 |
| N7 | Speicherformat | keine Versionskennung | Magic-Bytes und Formatversion an den Anfang schreiben |

### Nicht geprüft

`MatrixILGPU.cs` (87 KB), `DataNetILGPU.cs`, `CanvasChart.cs`, `CanvasTopic.cs`, `CanvasWindow`, `StopWatch.cs`, die XAML von `FFN_Window` und das Verhalten von `NPOIexcel` habe ich nicht im Detail gelesen. Insbesondere bei M3 hängt die Auswirkung davon ab, ob `CanvasChart` intern dispatcht.

---

## 13. Empfohlene Reihenfolge

1. **H1–H3** in `FFN` beheben: je eine Zeile. Danach die Parabel neu trainieren und die Fehlerkurve mit vorher vergleichen. Der Unterschied sollte deutlich sichtbar sein.
2. **H6** (Automatik starten) und **M3/M4** (Threading, leere Textboxen) in der Oberfläche.
3. **M1/M2**, damit gespeicherte Netze nach dem Laden genauso weiterlernen.
4. Die gleichen Korrekturen in **`FFN_ILGPU`** übernehmen, plus **H4/H5**.
5. Längerfristig: die gemeinsame Logik von `FFN` und `FFN_ILGPU` über ein Interface oder eine Basisklasse mit austauschbarem Matrix-Backend zusammenführen, damit Korrekturen nicht doppelt gemacht werden müssen.

---

## 14. Update 19.12.26: Stand von Paket 1.6.5

> Gelesen am Code von `43f5f3f` (18.12.26), gebaut als Release `1.6.5+43f5f3f` (0 Warnungen, 0 Fehler) und auf I7_HOME_25 (RTX 5060 Ti) gemessen. Messungen mit Zahlen: Journal `Claude-VS2026/MatrixFFN/Messungen/I7_191226/LIESMICH.md`. Abschnitte 1–13 bleiben als Stand von Oktober 2024 stehen.

### 14.1 Überblick heute

Die **Matrix-Klassen sind die Grundlage**, die Netze sind ein Anwendungsbeispiel darauf. Jede Matrix-Klasse gibt es dreimal, mit derselben API in den drei Formen aus Abschnitt 3:

| Ebene | CPU | ILGPU | DirectX 12 |
|---|---|---|---|
| Matrix | `Matrix` 1.3.1 | `MatrixILGPU` 1.4.1 | `MatrixDX` 0.1.1 (HLSL in `MatrixDX.hlsl`, beim Bau mit dxc nach DXIL übersetzt) |
| Gerät | – | `DeviceChoice_ILGPU` (Auto, GPU, CPU) | `DeviceChoice_DX` (Auto, GPU, CPU = WARP), `AcceleratorDX` |
| Normalisierung | `DataNet` 1.2.0, `Pattern` 1.1.0 | `DataNetILGPU` 1.4.0 | `DataNetDX` 0.1 |
| Netz | `FFN` 1.5.0 | `FFN_ILGPU` 1.5.0 | `FFN_DX` 0.1 |
| Fenster | `FFN_Window` 1.4.0 | `FFN_ILGPU_Window` 0.4.0 | `FFN_DX_Window` 0.1 |

Dazu `Double_ILGPU`, `Integer_ILGPU`, `String_ILGPU` (je 0.2.0: Einzelwerte mit CPU- und GPU-Seite), `MainWindow` (Auswahl der drei Fenster), `ParableDemo` (Beispiel ohne Oberfläche), `CanvasChart`, `CanvasTopic`, `CanvasWindow` 1.1.0, `StopWatch` 1.1.0, `Message` 0.3.0.

- **Excel** kommt über das Paket **DbaseFrame 1.1.13**, nicht mehr über NPOIwrap (`FFN.ReadExcelData`, `LoadDataFromExcel` gibt `bool` zurück).
- **`MatIl.cs`** ist seit 17.12.26 die Textdatei `MatIl.cs.md` und wird nicht gebaut (N6).
- **ILGPU:** Kontext, Gerät und Beschleuniger sind statisch für alle Instanzen gemeinsam (seit 15.12.26). Der Satz in Abschnitt 11, jede Operation kopiere das Ergebnis zurück auf die CPU, gilt für die Funktionen mit Ziel nicht mehr: Die Werte bleiben auf der GPU, bis `SynchronizeCPU` sie holt.
- **DirectX:** Die Sigmoide rechnet mit einer eigenen Exponentialfunktion (`ExpDouble`), `MatrixILGPU` mit `Math.Exp`. Gegen `Matrix` weichen deshalb 176 von 4018 Werten um höchstens 3 ULP ab, auf WARP und RTX gleich.

### 14.2 Zustand der Befunde aus Abschnitt 12

| # | Zustand 19.12.26 | Beleg |
|---|---|---|
| H1 | behoben (`netLayers[ 0 ]` in `Train_LocalData`) | Runde 15.12.26 |
| H2 | **bleibt, gewollt**: der Bias wird multipliziert (Entscheidung des Autors, keine Änderung vorgesehen) | Vorgabe 27.11.26 |
| H3 | behoben (Schleife über `inputArrayField.Length`) | Runde 15.12.26 |
| H4, H5 | behoben in `FFN_ILGPU`, `FFN_DX` übernimmt den Stand | Runde 15.12.26 |
| H6 | behoben (Automatik startet, Stopp, Sperren während des Laufs) | `FFN_Window` 1.1.9, 15.12.26 |
| M1 | behoben (`ReadDouble`) | `FFN.cs` Z. 529 |
| M2 | behoben: `learnRateTprev` und `weightsLearnrates` werden mitgespeichert; alte `.network`-Dateien laden dadurch nicht mehr | Runde 15.12.26 |
| M3 | behoben: der Trainings-Thread ruft `ForwardUiPredictNow( )` | `FFN_Window.xaml.cs` Z. 476/484 |
| M4 | behoben (Eingabefelder stürzen nicht mehr ab) | `FFN_Window` 1.1.9 |
| M5 | behoben: `SetLearningRate` skaliert `learnRateTprev` und weist 0, negativ, NaN ab | `FFN.cs` Z. 1160 |
| M6 | behoben: konstantes Feature gibt eine klare Ausnahme; die Suche über alle Paare bleibt (Form des Autors) | `DataNet` |
| N1 | behoben: `SaveData` schreibt `<Netz>.tmp` mit `File.Create` und ersetzt erst danach | `FFN.cs` Z. 426 |
| N2 | behoben: `MS_Sum` liefert die Wurzel, Form `out double` | `Matrix.cs` Z. 887–933 |
| N3 | offen: Excel im Fenster fest mit `useHeaders: false, 2, 1` | `FFN_Window.xaml.cs` Z. 786 |
| N4 | offen: `Predict` legt je Aufruf neue Matrizen an (gemessen 19.12.26: je Muster `FFN_ILGPU` 0,87 ms, `FFN_DX` 2,8 ms gegen 0,007 ms auf der CPU, Netz 2-40-20-10-1) | Messordner, BlockTest |
| N5 | offen: „medium error / epochs“ teilt ein zweites Mal | `FFN.cs` Z. 1027, 1102 |
| N6 | erledigt (`MatIl.cs.md`) | 17.12.26 |
| N7 | offen: keine Formatkennung in der Netzdatei | `FFN.cs` Z. 421 |

### 14.3 Neu gefunden am 19.12.26 (nur gelesen bzw. gemessen, nichts geändert)

| # | Ort | Beobachtung |
|---|---|---|
| A1 | `MatrixILGPU( acc, x, y, 0.0 )` | lädt auch eine reine Nullmatrix ganz von der CPU hoch (`CopyFromCPU`); `MatrixDX` tut das bei 0 nicht. Gemessen in einer Kopie mit `MemSetToZero` bei 0: Block von x ab 16384 Mustern etwa zwei- bis dreimal schneller, Ergebnis bitgleich (Messordner, Gegenprobe in vier abwechselnden Läufen). **Behoben in Paket 1.7.0** (`4944f2e`, `MatrixILGPU` 1.5.0), am Commit nachgemessen. **Update 19.12.26:** `FFN_ILGPU.PredictBlock` im Paket 1.7.1 (`b57ad3a`, `FFN_ILGPU` 1.6.0), Block von x mit vorhandenen Funktionen ( Bias je Kachel als Blockmatrix, kein eigener Kernel ); `FFN` und `FFN_DX` folgen in Paket 1.7.2 (`c9ff3d4`, `FFN` 1.6.0, `FFN_DX` 0.2.0) |
| A2 | jeder Konstruktor von `MatrixILGPU` | fordert alle Kernel neu an (`LoadAutoGroupedStreamKernel`, aus dem Cache des gemeinsamen Beschleunigers) |
| A3 | `MatrixILGPU` | die Kernel-Funktionen (`…_Kernel`) sind `public` und stehen damit in der API des Pakets |
| A4 | Feldname | `FFN.normalizeData`, aber `FFN_ILGPU`/`FFN_DX.normaliseData` |
| A5 | Repo | `_site/` und `api/` (docfx) sind vom Stand vor DX und `FFN_ILGPU_Window`; `MatrixFFN.csproj.user` und `FolderProfile.pubxml.user` sind versioniert |
| A6 | `FFN.SaveData` | speichert nichts, solange `epochsNumber == 0` (ungelerntes Netz), ohne Meldung. **Update 19.12.26:** gilt auch für `FFN_ILGPU` und `FFN_DX`; beim Bau des FitBlock-Tests aufgefallen (Startnetz nicht gespeichert, Laden scheiterte mit `FileNotFoundException`), im Test mit `epochsNumber = 1` vor dem Speichern umgangen, im Paket nicht geändert |

### 14.4 Block von x

Ein Block von x (viele Eingaben als eine Matrix `( Muster, Knoten )` durch das Netz) gibt für alle drei Netze **bitgleich** dasselbe wie `Predict` je Muster, gemessen am 19.12.26 mit einem Nachbau über die öffentliche Matrix-API (ohne Änderung am Paket). Im Paket gibt es dafür noch keine Funktion; der Entwurf `PredictBlock` vom 30.11.26 (`657b8c5`) liegt nur im Zweig `sicherung-vor-reset-011226`. Zahlen und Entscheidungsvorlage: Messordner.

**Update 19.12.26:** Im Paket gibt es den Block von x inzwischen als `PredictBlock( inputs, window )` in allen drei Netzen (1.7.1 `FFN_ILGPU`, 1.7.2 `FFN` und `FFN_DX`; Abschnitt 14.3, A1).

### 14.5 Lernen im Block (`FitBlock` / `TrainBlock`, Paket 1.7.3)

Seit `c136d30` lernen alle drei Netze auch im Block (Entscheidung 19.12.26: „1 ja 2 ja 3 ja, FitBlock in alle drei Netze“):

- `FitBlock( inputs, outputs, epochs, block = 1, random = null )` neben `Fit`: Ziehung je Epoche wie `Fit`, dann Blöcke zu `block` Mustern (der letzte kleiner); `block = 1` ist Live-Lernen.
- `TrainBlock( inputs, outputs, index, start, count )` rechnet einen Block wie `Train` in Matrixform `( Muster, Knoten )`:
  - Die Gewichte bekommen das Mittel über den Block (`1 / count`).
  - Der Bias wird mit dem Mittel seines Gradienten je Knoten multipliziert (H2 bleibt).
  - Lernraten und Bias werden je Block als Zeilen wiederholt.
  - Bei `count = 1` ist er bitgleich zu `Train`.
- Puffer je Blockgröße (`BlockBuffer`, ein Wörterbuch); `FreeNetMatrices` bzw. bei `FFN` `LoadData` vergessen sie, weil sie nur zu den alten Schichten passen.

Gemessen (README, Anhang „Learning in blocks“):
- Der Test ist bitgleich zu `Train` und zur Folge `TrainBlock`; der Block gleicht dem Mittel der Einzelschritte bis 5e-16.
- Elf kaputte Kopien werden alle erkannt.
- Kachelgrößen: CPU 16–256, ILGPU 256–4096, DX 4096–16384.
- Bei gleicher Schrittzahl lernt der Block mindestens so gut wie live, bei gleicher Epochenzahl schlechter (ein Block ist ein Schritt).

Offen:
- **A7:** `FFN_DX` (weniger `FFN_ILGPU`) hat je Block einen festen Aufwand von 10–15 ms. Vermutung, nicht gemessen: `RepeatRow` lädt die Zeilen der Lernraten und des Bias je Block über die CPU-Seite hoch und synchronisiert dafür jedes Mal; dazu kommt der Bias-Schritt auf der CPU.
- `FitBlock` ist nicht in den Fenstern.

**Update 19.12.26 (Paket 1.7.4, `32141b5`; Entscheidungen „1 ja 2 ja und recommended Blockgröße als standard anzeigen“, „ja, A7-Fix in beide Netze, dann README“):**
- **A7 erledigt.** Schrittweise gemessen an einer Kopie von `FFN_DX`: Lernraten und Bias liefen je Block über die CPU-Seite (`SynchronizeCPU` = voller Umlauf zur Grafikkarte). Behoben in `FFN_ILGPU` und `FFN_DX` ohne Änderung der Rechnung:
  - `BlockBuffer.ratesUploaded`: Lernratenzeilen einmal je Blockgröße hochladen; `ForgetBlockRates( )` in `DataNetInit` und `SetLearningRate`.
  - `biasOnCpu`: nach einem Block mit `count > 1` ist die CPU-Seite des Bias aktuell, `RepeatRow( …, rowOnCpu )` lädt ihn dann nicht erneut herunter; `Train`, `Train_LocalData`, ein Block mit `count = 1` und `FreeBlockBuffers` setzen ihn zurück.
  - Test: neuer Fall gemischte Folge gegen `FFN` (bis 1,3e-16), 136/136; vier kaputte Kopien, drei vom neuen Fall erkannt, die vierte (Bias nie mehr herunterladen) nur von den alten Fällen.
  - `FFN_ILGPU` 1,1- bis 1,6-mal schneller in beiden Reihenfolgen; `FFN_DX` streut zwischen zwei Läufen desselben Baus bis Faktor 5 (Ursache offen).
- **Fenster:** Feld „block size ( 1 = Fit )“ in allen drei Fenstern, Vorgabe 64 / 1024 / 4096 (gemessen schnellste Blockgröße je Netz); 1 lernt wie bisher mit `Fit`. Nicht geklickt.
