# minihnsw nasıl çalışır (Türkçe kısa anlatım)

Bu not, koddaki her fonksiyonu kendi cümlelerinle anlatabilmen için yazıldı. Önce
`src/minihnsw/reference.py` dosyasını oku: aynı algoritmanın yavaş ama okunaklı hali.
`_kernels.py` aynı fonksiyon adlarıyla aynı şeyi düz diziler üzerinde, Numba ile hızlı yapar.
İkisi aynı tohumla (seed) birebir aynı grafı kurar; bunu `test_kernels_reproduce_reference_graph`
testi doğrular.

## 1. Problem
Elimizde N vektör var. Bir sorgu vektörüne en yakın k tanesini istiyoruz. Kaba kuvvet
(brute force) N mesafenin hepsini hesaplar: kesin ama N ile doğrusal büyür. HNSW, mesafelerin
çok küçük bir kısmını hesaplayıp neredeyse her zaman doğru cevabı bulur. "Neredeyse"
kısmını **recall@10** ile ölçüyoruz: gerçek 10 komşunun kaçını bulduk.

## 2. Fikir: küçük dünya grafı + katmanlar
* Her vektör bir düğüm. Her düğüm kendine yakın birkaç düğüme bağlı (en fazla M, katman 0'da 2M).
* Arama "açgözlü" yürüyüştür: bir düğümden başla, komşulardan sorguya daha yakın olana geç,
  daha iyisi kalmayınca dur.
* Sorun: tek katmanlı grafta uzun mesafeyi küçük adımlarla yürümek yavaş. Çözüm: üst katmanlar.
  Her düğümün bir seviyesi var; seviye `floor(-ln(U) * mL)` ile çekiliyor, `mL = 1/ln(M)`.
  Böylece her üst katmanda düğümlerin yaklaşık 1/M'i kalıyor (M=16 için 1M düğümde
  katmanlar ~1M, 62k, 3.9k, 244, 15, 1). Üst katmanlar otoyol gibi: uzun atlamalar yapıp
  hedef bölgeye iniyorsun, alt katmanda ince arama yapıyorsun. Bu, atlama listesinin
  (skip list) graf versiyonu.

## 3. Fonksiyonlar
| Fonksiyon | Ne yapar |
|---|---|
| `random_level` | Geometrik dağılımla seviye çeker. P(seviye ≥ l) = M^-l. |
| `search_layer` (Algoritma 2) | Bir katmanda en-iyi-önce arama. İki yığın (heap): `candidates` (genişletilecek en yakın düğüm, min-heap) ve `results` (şu ana kadarki en iyi ef düğüm, max-heap). En yakın aday, sonuçların en kötüsünden uzaksa durur. `ef` büyüdükçe daha çok düğüm gezilir: recall artar, hız düşer. |
| `greedy_descent` | Üst katmanlarda ef=1 araması: daha yakın komşu kalmayana dek adım at, sonra bir alt katmana in. |
| `select_heuristic` (Algoritma 4) | Adayları yakından uzağa gez; bir aday, zaten seçilmiş her komşuya sorgudan daha uzaksa seç. Yani "zaten seçtiğim bir komşunun arkasında duran" adayı alma. Sonuç: komşular farklı yönlere bakar, kümeler arasında köprü kalır. Basit "en yakın M" (Algoritma 3) kümeli veride kopuk graf üretir. |
| `insert` (Algoritma 1) | Yeni düğüm için seviye çek; üst katmanlardan açgözlü in; kendi seviyesinden 0'a kadar her katmanda `ef_construction` aday bul, sezgisel ile M tane seç, çift yönlü bağla. Komşunun listesi taşarsa onun listesini de aynı sezgisel ile yeniden seç. |
| `knn_batch` (Algoritma 5) | Sorgu: en üstten açgözlü in, katman 0'da `ef` ile ara, en iyi k'yı döndür. Sorgular iş parçacıklarına bölünür; graf salt okunur olduğu için kilit gerekmez. |
| `batch_connect` / `batch_backlink` | Paralel inşa. Bir grup yeni düğüm aynı anda mevcut grafta arar ve kendi listesini yazar (kimse onlara henüz işaret etmediği için çakışma yok). Sonra ters kenarlar (hedef düğüm, katman) çiftlerine göre gruplanır, her grubu tek iş parçacığı işler. Kilitsiz ve iş parçacığı sayısından bağımsız olarak deterministik. Bedeli: aynı gruptaki düğümler birbirini göremez, o yüzden grup boyu indeks boyunun %0.2'si. |

## 4. Bellek düzeni
* `links0 (N, 2M)`: katman 0 komşuları. 1M düğüm, M=16 için 128 MB.
* Üst katmanlar tek bir havuzda (`linksU`): düğüm i'nin l. katman listesi `upper_off[i] + l - 1`
  satırında. Düğümlerin sadece ~1/M'i yukarıda olduğu için ayrı ayrı dizi ayırmaya gerek yok.
* `visited` dizisi her aramada sıfırlanmaz: her aramaya yeni bir "etiket" sayısı verilir,
  `visited[i] == etiket` ise ziyaret edilmiş demektir. 1M'lik diziyi her sorguda sıfırlamak,
  aramanın kendisinden pahalı olurdu.

## 5. Parametreler
* `M`: düğüm başına bağlantı. Büyük M: daha iyi recall, daha çok bellek, daha yavaş inşa.
* `ef_construction`: inşa sırasında aday sayısı. Grafın kalitesini belirler.
* `ef`: sorgu sırasında aday sayısı. Recall-hız takasını sorgu anında ayarlar.

## 6. Sonradan eklenenler
* **Silme (`mark_deleted`)**: Düğüm graftan çıkarılmaz, sadece "silindi" işaretlenir.
  Arama ondan geçmeye devam eder (graf kopmasın diye) ama sonuç olarak döndürmez.
  Filtreli aramayla aynı mekanizma. Radar'da düzeltilmiş bir raporu yeniden indekslemek =
  eski parçaları sil + yenilerini ekle.
* **int8 kuantizasyon**: Her koordinat 8 bitlik bir tamsayıya çevrilir, x ≈ ölçek × kod.
  Bellek yaklaşık 4 kat azalır (SIFT1M'de 512 MB → 132 MB). Bedeli: birbirine bir kuantizasyon
  adımından yakın komşular ayırt edilemez, recall bir tavana takılır.
* **Vektör başına ölçek (`_encode_int8`)**: Eskiden tüm veri için tek ölçek vardı; bütün verideki
  en büyük koordinat herkesin adım boyunu belirliyordu. Şimdi her vektör kendi en büyük
  koordinatı 127 olacak şekilde gerilir ve kendi ölçeğini (4 bayt) saklar. Ölçek |x| / |kod|
  seçilir: çözülen vektörün uzunluğu aslıyla aynı kalır, yuvarlama sadece yönü değiştirir.
  GloVe'da ef=512'de recall 0,911 → 0,922 (float: 0,929), SIFT'te 0,973 → 0,984.
* **Döndürme (rotation)**: Kuantizasyondan önce vektörler rastgele bir ortogonal matrisle
  çarpılır. Ortogonal dönüşüm mesafeleri ve iç çarpımları değiştirmez, ama vektörün
  "enerjisini" koordinatlara eşit dağıtır. Tek global ölçekle etkisi büyüktü; vektör
  başına ölçekle katkısı küçük.
* **Yeniden sıralama (rerank)**: Graf araması int8 kodlarla yapılır, en iyi 40 aday tam
  hassasiyetli vektörlerle (diskte durabilir, `np.memmap`) yeniden sıralanır. Recall tavanı
  tamamen kalkar.
