# Hasil Eksperimen Teknis KUTIP.AI (Bab 5 Technical Report)

## 1. Tabel Perbandingan Utama Antar-Skenario

| Kode | Kondisi Audio | Model Lokal | Prompt ID+EN | Kata (N) | S | D | I | WER (%) | CER (%) | Avg Latency | Avg RTF |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | Clean Speech (Clip 1-3) | `mlx-community/whisper-small-mlx` | Aktif | 192 | 17 | 6 | 3 | **13.54%** | 4.29% | 175.5 ms | 0.036 |
| **E1** | Press Conference Crowd Noise (Clip 4-5) | `mlx-community/whisper-small-mlx` | Aktif | 117 | 20 | 6 | 2 | **23.93%** | 9.45% | 167.4 ms | 0.037 |
| **E2a** | Clean Tanpa Prompt (Clip 1-3) | `mlx-community/whisper-small-mlx` | Mati | 192 | 25 | 0 | 94 | **61.98%** | 33.64% | 202.8 ms | 0.051 |
| **E2b** | Crowd Noise Tanpa Prompt (Clip 4-5) | `mlx-community/whisper-small-mlx` | Mati | 117 | 21 | 3 | 3 | **23.08%** | 8.01% | 154.6 ms | 0.037 |
| **E3a** | Clean + Model Base-MLX (Clip 1-3) | `mlx-community/whisper-base-mlx` | Aktif | 192 | 38 | 1 | 6 | **23.44%** | 8.66% | 64.9 ms | 0.014 |
| **E3b** | Crowd Noise + Model Base-MLX (Clip 4-5) | `mlx-community/whisper-base-mlx` | Aktif | 117 | 42 | 1 | 8 | **43.59%** | 14.95% | 62.4 ms | 0.015 |

## 2. Rincian Per Klip Audio pada Konfigurasi Utama (`whisper-small-mlx` + Prompt Aktif)

| ID Sampel | Kondisi Rekaman | Kata (N) | S | D | I | WER (%) | CER (%) | Avg Latency | Avg RTF |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S1_KuasaHukum` | Clean (+Filler) | 62 | 6 | 4 | 2 | **19.35%** | 8.51% | 191.8 ms | 0.030 |
| `S2_JaksaPenuntut` | Clean (+Filler) | 64 | 7 | 2 | 1 | **15.62%** | 3.46% | 171.3 ms | 0.046 |
| `S3_RizkiWardana` | Clean (+Filler) | 66 | 4 | 0 | 0 | **6.06%** | 1.12% | 167.6 ms | 0.029 |
| `S4_JubirKPK` | Real Crowd Noise | 57 | 7 | 5 | 1 | **22.81%** | 9.62% | 197.8 ms | 0.034 |
| `S5_UsaiVonis` | Real Crowd Noise | 60 | 13 | 1 | 1 | **25.00%** | 9.31% | 150.0 ms | 0.039 |

## 3. Transkrip Aktual Per Klip (Konfigurasi Utama)

- **`S1_KuasaHukum` (clean):** Selamat siang rekan-rekan media. Kami dari legal team BAPA RISQ warna ingin menyampaikan official statement terkait sidang hari ini. Kelayan kami sangat menghormati. Namun dakwaan gratifikasi dan money laundering Senila yang 15 miliar rupiah, menurut pasal 12 undang-undang, tipik kor itu tidak didukung strong evidence. Kami tegaskan tidak ada abuse of power maupun conflict of interest dalam kebijakan klien kami.
- **`S2_JaksaPenuntut` (clean):** Terkait perkara terdakwa reskiwardana, tim jagsa penuntut umum telah menghadirkan saksi mahkuata dan saksi ahli yang memperkuat seluruh surat dakwaan kami. Berdasarkan fakta persidangan, aliran dan suap sebesar 8 miliar rupiah terbukti menimbulkan kerugian negara dan memenuhi syarat burden of proof sesuai pasal 3. Karena itu kami menuntut pidana 10 tahun. Penjara serta uang pengganti penuh. Berdasarkan asal aurit dan... Eee, barang buktisah.
- **`S3_RizkiWardana` (clean):** Saya hadir hari ini sebagai bentuk penghormatan terhadap asas presumption of innocent dan proses hukum yang berlaku. Semua tuduhan obstruction of justice yang diarahkan kepada saya sama sekali tidak benar dan hanya framing sepihak. Terkait langkah freezing asset oleh benyidik, saya masih no comment. Dan akan menjawabnya lewat nota pembelahan atau pleidoi pekan depan. Silahkan rekan wartawan melakukan follow up langsung pada alat bukti di persidangan.
- **`S4_JubirKPK` (noisy):** Sebagai bagian dari komitmen law enforcement, KPK terus melakukan asset recovery terkait dukaan tindak pidana pencucian uang yang mengalir keluar negara. Informasi awal dari whistleblower. Serta keterangan witness kunci sangat membantu penyidik menetapkan tersangka baru. Apabila pihak kuasa hukum mengajukan peraperaan dilan, kami siap menghadapinya dan segerama, realis, press release resmi sehore ini.
- **`S5_UsaiVonis` (noisy):** Secara on the record, kami menyatakan keberatan atas ponis lima tahun penjara yang bijatukan mejelis hakim harim. Karena mengabaikan catatan Compliance Project. Tim kuasa hukum telah memiliki legal standing yang kuat untuk segera menghajukan banding. Sehingga kasasi apabila diperlukan. Tidak pada tahap akhir masih ditemukan kecilapan hasil terkait Pasal 18. Kami juga menyiapkan langkah-langkah sering jauhan. Kembali. Atau judicial review.

## 4. Detail Alignment Kata (Bahan Tabel Error Analysis Bab 5)

### [Baseline] Clean Speech (Clip 1-3) (`mlx-community/whisper-small-mlx`, Prompt Aktif)
```text
=== SENTENCE 1 ===

REF: selamat siang rekan-rekan media kami dari legal team bapak rizki wardana ingin menyampaikan official statement terkait sidang hari ini   klien kami sangat menghormati due process of law namun dakwaan gratifikasi dan money laundering ****** senilai 15 miliar rupiah menurut pasal 12 undang-undang ***** tipikor itu tidak didukung strong evidence kami tegaskan tidak ada abuse of power maupun conflict of interest dalam kebijakan klien kami terkait perkara terdakwa        rizki wardana tim jaksa penuntut umum telah menghadirkan saksi  mahkota dan saksi ahli yang memperkuat seluruh surat dakwaan kami berdasarkan fakta persidangan aliran dana suap sebesar 8 miliar rupiah terbukti menimbulkan kerugian negara dan memenuhi syarat burden of proof sesuai pasal 3 karena itu kami menuntut pidana 10 tahun penjara serta uang pengganti penuh berdasarkan hasil audit dan *** barang    bukti sah saya hadir hari ini sebagai bentuk penghormatan terhadap asas presumption of innocence dan proses hukum yang berlaku semua tuduhan obstruction of justice yang diarahkan kepada saya sama sekali tidak benar dan hanya framing sepihak terkait langkah freezing asset oleh penyidik saya masih no comment dan akan menjawabnya lewat nota  pembelaan atau pleidoi pekan depan  silakan rekan wartawan melakukan follow up langsung pada alat bukti di persidangan
HYP: selamat siang rekan-rekan media kami dari legal team  bapa  risq   warna ingin menyampaikan official statement terkait sidang hari ini kelayan kami sangat menghormati *** ******* ** *** namun dakwaan gratifikasi dan money laundering senila    yang 15 miliar rupiah menurut pasal 12 undang-undang tipik     kor itu tidak didukung strong evidence kami tegaskan tidak ada abuse of power maupun conflict of interest dalam kebijakan klien kami terkait perkara terdakwa reskiwardana ******* tim jagsa penuntut umum telah menghadirkan saksi mahkuata dan saksi ahli yang memperkuat seluruh surat dakwaan kami berdasarkan fakta persidangan aliran  dan suap sebesar 8 miliar rupiah terbukti menimbulkan kerugian negara dan memenuhi syarat burden of proof sesuai pasal 3 karena itu kami menuntut pidana 10 tahun penjara serta uang pengganti penuh berdasarkan  asal aurit dan eee barang buktisah *** saya hadir hari ini sebagai bentuk penghormatan terhadap asas presumption of  innocent dan proses hukum yang berlaku semua tuduhan obstruction of justice yang diarahkan kepada saya sama sekali tidak benar dan hanya framing sepihak terkait langkah freezing asset oleh benyidik saya masih no comment dan akan menjawabnya lewat nota pembelahan atau pleidoi pekan depan silahkan rekan wartawan melakukan follow up langsung pada alat bukti di persidangan
                                                              S     S       S                                                                     S                           D       D  D   D                                                     I       S                                                     I       S                                                                                                                                                                      S       D         S                                               S                                                                                                   S                                                                                                                                                                                                                  S     S       I               S   D                                                                                      S                                                                                                                                                                                            S                                                                S                                 S                                                                           

=== SUMMARY ===
number of sentences: 1
substitutions=17 deletions=6 insertions=3 hits=169

mer=13.33%
wil=21.29%
wip=78.71%
wer=13.54%

```

### [E1] Press Conference Crowd Noise (Clip 4-5) (`mlx-community/whisper-small-mlx`, Prompt Aktif)
```text
=== SENTENCE 1 ===

REF: sebagai bagian dari komitmen law enforcement kpk terus melakukan asset recovery terkait dugaan tindak pidana pencucian uang yang mengalir     ke   luar negeri senilai 2 million dollars informasi awal dari whistleblower serta keterangan witness kunci sangat membantu penyidik menetapkan tersangka baru apabila pihak kuasa hukum mengajukan ********** praperadilan kami siap menghadapinya dan   segera merilis press release resmi   sore ini secara on the record kami menyatakan keberatan atas vonis    5 tahun penjara yang dijatuhkan majelis hakim  hari ini karena mengabaikan catatan compliance  proyek tim kuasa hukum telah memiliki legal standing yang kuat untuk segera  mengajukan banding   hingga kasasi apabila diperlukan  jika pada tahap akhir masih ditemukan kekhilafan hakim terkait pasal 18 kami juga menyiapkan *************** langkah peninjauan kembali atau judicial review
HYP: sebagai bagian dari komitmen law enforcement kpk terus melakukan asset recovery terkait dukaan tindak pidana pencucian uang yang mengalir keluar negara ****** ******* * ******* ******* informasi awal dari whistleblower serta keterangan witness kunci sangat membantu penyidik menetapkan tersangka baru apabila pihak kuasa hukum mengajukan peraperaan        dilan kami siap menghadapinya dan segerama  realis press release resmi sehore ini secara on the record kami menyatakan keberatan atas ponis lima tahun penjara yang  bijatukan mejelis hakim harim *** karena mengabaikan catatan compliance project tim kuasa hukum telah memiliki legal standing yang kuat untuk segera menghajukan banding sehingga kasasi apabila diperlukan tidak pada tahap akhir masih ditemukan  kecilapan hasil terkait pasal 18 kami juga menyiapkan langkah-langkah  sering     jauhan kembali atau judicial review
                                                                                                  S                                                 S      S      D       D D       D       D                                                                                                                                                                   I            S                                    S       S                          S                                                             S    S                             S       S           S   D                                             S                                                                                S                S                               S                                           S     S                                                     I       S          S                             

=== SUMMARY ===
number of sentences: 1
substitutions=20 deletions=6 insertions=2 hits=91

mer=23.53%
wil=37.36%
wip=62.64%
wer=23.93%

```

### [E2a] Clean Tanpa Prompt (Clip 1-3) (`mlx-community/whisper-small-mlx`, Prompt Mati)
```text
=== SENTENCE 1 ===

REF: selamat siang rekan-rekan media kami dari legal team bapak rizki wardana ingin menyampaikan official statement terkait sidang hari ini   klien kami sangat menghormati ****** due process of law namun dakwaan gratifikasi dan        money laundering senilai 15 miliar rupiah menurut pasal 12 undang-undang ***** tipikor itu tidak didukung strong evidence kami tegaskan tidak ada abuse of power maupun conflict of interest dalam kebijakan klien kami terkait perkara terdakwa rizki wardana tim jaksa penuntut umum telah menghadirkan saksi  mahkota dan saksi ahli yang memperkuat seluruh surat dakwaan kami berdasarkan fakta persidangan aliran dana suap sebesar 8 miliar rupiah terbukti menimbulkan kerugian negara dan memenuhi syarat burden of proof sesuai pasal 3 *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** *** ****** ***** ****** ******** karena itu kami menuntut pidana 10 tahun penjara serta uang pengganti penuh berdasarkan hasil audit dan *** barang bukti sah saya hadir hari ini sebagai bentuk penghormatan terhadap asas presumption of innocence dan proses hukum yang berlaku semua tuduhan obstruction of justice yang diarahkan kepada saya sama sekali tidak benar dan hanya framing sepihak terkait langkah freezing asset oleh penyidik saya masih no comment dan akan menjawabnya lewat nota  pembelaan atau **** pleidoi pekan depan  silakan rekan wartawan melakukan follow up langsung pada alat bukti di persidangan
HYP: selamat siang rekan-rekan media kami dari legal team  bapa  risq   warna ingin menyampaikan      ovc statement terkait sidang hari ini kelayan kami sangat menghormati kemati  du process of law namun dakwaan gratifikasi dan manilondring     senila    yang 15 miliar rupiah menurut pasal 12 undang-undang tipik     kor itu tidak didukung strong evidence kami tegaskan tidak ada abuse of power maupun conflict of interest dalam kebijakan klien kami terkait perkara terdakua reski   warna tim jagsa penuntut umum telah menghadirkan saksi mahkuata dan saksi ahli yang memperkuat seluruh surat dakuaan kami berdasarkan fakta persidangan aliran  dan swap sebesar 8 miliar rupiah terbukti menimbulkan kerugian negara dan memenuhi syarat burden of proof sesuai pasal 3 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 000 terima kasih kerana menonton karena itu kami menuntut pidana 10 tahun penjara serta uang pengganti penuh berdasarkan  asal aurit dan eee barang bukti sah saya hadir hari ini sebagai bentuk penghormatan terhadap asas presumption of  innocent dan proses hukum yang berlaku semua tuduhan obstruction of justice yang diarahkan kepada saya sama sekali tidak benar dan hanya framing sepihak terkait langkah freezing asset oleh benyidik saya masih no comment dan akan menjawabnya lewat nota pembelahan atau play   doh-i pekan depan silahkan rekan wartawan melakukan follow up langsung pada alat bukti di persidangan
                                                              S     S       S                           S                                         S                              I   S                                                         S          S       S                                                     I       S                                                                                                                                                         S     S       S         S                                               S                                                    S                                              S    S                                                                                                                   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I   I      I     I      I        I                                                                                             S     S       I                                                                                                       S                                                                                                                                                                                            S                                                                S         I       S                    S                                                                           

=== SUMMARY ===
number of sentences: 1
substitutions=25 deletions=0 insertions=94 hits=167

mer=41.61%
wil=49.21%
wip=50.79%
wer=61.98%

```

### [E2b] Crowd Noise Tanpa Prompt (Clip 4-5) (`mlx-community/whisper-small-mlx`, Prompt Mati)
```text
=== SENTENCE 1 ===

REF: sebagai bagian dari komitmen law enforcement kpk terus melakukan asset recovery terkait dugaan tindak pidana pencucian uang yang mengalir     ke   luar negeri senilai 2 million dollars informasi awal dari whistleblower serta keterangan witness kunci sangat membantu penyidik menetapkan tersangka baru apabila       pihak kuasa hukum mengajukan ********** praperadilan kami siap menghadapinya dan   segera merilis press release resmi  sore ini secara on the record kami menyatakan keberatan atas vonis    5 tahun penjara yang dijatuhkan majelis hakim  hari ini karena mengabaikan catatan compliance  proyek tim kuasa hukum telah memiliki legal standing yang kuat untuk segera mengajukan banding hingga kasasi apabila diperlukan jika pada tahap akhir masih ditemukan ***** kekhilafan hakim terkait pasal 18 kami juga menyiapkan *************** langkah peninjauan kembali atau         judicial review
HYP: sebagai bagian dari komitmen law enforcement kpk terus melakukan asset recovery terkait dugaan tindak pidana pencucian uang yang mengalir keluar negara kering senilai 2  milion dollars informasi awal dari whistleblower serta keterangan witness kunci sangat membantu penyidik menetapkan tersangka baru apabila pihakkuasah ***** hukum mengajukan peraperaan        dilan kami siap menghadapinya dan segerama  realis press release resmi suara ini secara on the record kami menyatakan keberatan atas ponis lima tahun penjara yang  bijadukan mejilis hakim harim *** karena mengabaikan catatan compliance project tim kuasa hukum telah memiliki legal standing yang kuat untuk segera mengajukan banding hingga kasasi apabila diperlukan jika pada tahap akhir masih ditemukan kecil          8 hasil berkait pasal 18 kami juga menyiapkan langkah-langkah  sering     jauhan kembali atau judice-outreview ******
                                                                                                                                                    S      S      S                 S                                                                                                                                               S     D                           I            S                                    S       S                         S                                                             S    S                             S       S           S   D                                             S                                                                                                                                                                    I          S     S       S                                             I       S          S                             S      D

=== SUMMARY ===
number of sentences: 1
substitutions=21 deletions=3 insertions=3 hits=93

mer=22.50%
wil=36.82%
wip=63.18%
wer=23.08%

```

### [E3a] Clean + Model Base-MLX (Clip 1-3) (`mlx-community/whisper-base-mlx`, Prompt Aktif)
```text
=== SENTENCE 1 ===

REF: selamat siang ****** **** rekan-rekan media kami dari legal team bapak rizki wardana ingin menyampaikan official statement terkait ** sidang hari ini   klien kami sangat menghormati ***** due process of law namun dakwaan gratifikasi dan money laundering senilai 15 miliar rupiah menurut pasal 12 undang-undang tipikor itu tidak ** didukung strong evidence kami tegaskan tidak ada abuse of power maupun conflict of interest dalam kebijakan klien kami terkait perkara terdakwa rizki wardana tim jaksa penuntut umum telah menghadirkan    saksi mahkota dan saksi ahli yang memperkuat seluruh surat dakwaan kami **** berdasarkan fakta persidangan aliran dana suap sebesar 8     miliar   rupiah    terbukti menimbulkan kerugian negara dan memenuhi syarat burden of proof sesuai pasal      3 karena itu kami menuntut pidana 10 tahun penjara serta uang pengganti penuh berdasarkan hasil audit dan barang  bukti sah saya hadir hari ini sebagai bentuk penghormatan terhadap asas presumption of innocence dan  proses hukum yang berlaku semua tuduhan obstruction of justice yang  diarahkan kepada saya sama sekali tidak benar dan hanya framing sepihak terkait langkah freezing asset oleh penyidik saya masih no comment dan akan menjawabnya lewat  nota  pembelaan atau pleidoi pekan depan   silakan rekan wartawan melakukan follow up langsung pada alat bukti di persidangan
HYP: selamat siang mereka akan   merakakan media kami dari legal  tim bahwa paris   gluar  dana mengyampakan official statement terkait si    dan hari ini kelayan kami sangat menghormati manti due process of law namun dakwaan gratifikasi dan money laundering  senila 15    mio ****** menurut pasal 12        undang tipikor itu tidak di   dukung strong evidence kami tegaskan tidak ada abuse of power maupun conflict of interest dalam kebijakan klien kami terkait perkara terdakwa reski   warna tim jaxel penuntut umum telah menghadirkan saksimah    kota dan sakri ahli yang memperkuat seluruh surat dakwaan kami beda      seakan fakta persidangan aliran  dan suap sebesar 8 miliaropia terbukti menimbuhkan          ke   rugian negara dan memenuhi sharet burden of proof sesuai pasal tinggi karena itu kami menuntut pidana 10 tahun penjara serta uang pengganti penuh berdasarkan  asal  awri dan barang buktis sah saya hadir hari ini sebagai bentuk   pohormatan terhadap asas presumption of  innocent dan process hukum yang berlaku semua tuduhan obstruction of justice yang diharapkan kepada saya sama sekali tidak benar dan hanya framing sepihak terkait langkah freezing asset oleh penyidik saya masih no comment dan akan menjawabnya lewat notap pembelahan atau pleidoi pekan depan kesilakan rekan wartawan melakukan follow up langsung pada alat bukti di persidangan
                        I    I           S                          S     S     S       S     S            S                             I      S                S                             I                                                                         S         S      D                              S                    I        S                                                                                                                                            S       S         S                                         S       S         S                                                    I           S                             S                         S        S           S           S        S                          S                                   S                                                                                             S     S                 S                                                   S                                      S           S                                                                       S                                                                                                                                                                 S          S                                  S                                                                           

=== SUMMARY ===
number of sentences: 1
substitutions=38 deletions=1 insertions=6 hits=153

mer=22.73%
wil=38.11%
wip=61.89%
wer=23.44%

```

### [E3b] Crowd Noise + Model Base-MLX (Clip 4-5) (`mlx-community/whisper-base-mlx`, Prompt Aktif)
```text
=== SENTENCE 1 ===

REF: sebagai bagian dari komitmen law enforcement kpk terus melakukan asset recovery terkait dugaan   tindak pidana pencucian uang yang mengalir ke luar ****** negeri senilai 2 million dollars informasi awal dari whistleblower serta keterangan witness kunci sangat membantu  penyidik menetapkan ****** tersangka baru apabila pihak kuasa hukum mengajukan  praperadilan kami siap menghadapinya dan segera **** merilis press release resmi sore ini secara    on the record kami menyatakan keberatan atas   vonis    5 tahun penjara yang dijatuhkan majelis hakim hari ini karena mengabaikan    catatan compliance  proyek tim kuasa hukum telah memiliki    legal standing yang kuat untuk  segera mengajukan banding *** ***** *****     hingga kasasi apabila  diperlukan   jika pada tahap akhir ******     masih ditemukan kekhilafan hakim terkait *** pasal 18 kami juga menyiapkan         langkah peninjauan kembali  atau judicial review
HYP: sebagai bagian dari komitmen law enforcement kpk terus melakukan asset recovery terkait   juga entingda kindah pencujian uang yang mengalir ke luar negara   akri senilai 2  milion dollars informasi awal dari whistleblower serta ketarangan witness culti sangat membantu penyiitik menetapkan terasa     angka baru apabila pihak kuasa hukum mengajukan peraperadilan kami siap  penghadapnya dan segera mari    list press release rasmi sore ini secara under *** record kami menyatakan keberatan atau sponise lima tahun peljara yang  dijadukan memilis hakim hari ini  darna    mengabai kancaratan compliance project tim kuasa hukum telah  memilih kilaigal standing yang kuat untuk segarah mengajukan banding tim kuasa hukum menurutkan    apa    gila diperlokani hingga pada tahap akhir emasih dikenukan   terkait       avan hagin terkait pas    al 18 kami juga mengyapkan langkah-langkah terinjawan kembali atual judicial review
                                                                                                  S        S      S         S                                 I      S                 S                                                          S             S                         S                 I         S                                                       S                       S               I       S                   S                     S   D                                     S       S    S             S               S       S                     S           S          S                  S                              S        S                                S                      I     I     I          S      S       S           S      S                       I         S         S          S     S           I     S                       S               S          S             S                

=== SUMMARY ===
number of sentences: 1
substitutions=42 deletions=1 insertions=8 hits=74

mer=40.80%
wil=62.26%
wip=37.74%
wer=43.59%

```
