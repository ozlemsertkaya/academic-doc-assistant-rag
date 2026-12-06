# Örnek test soruları / Sample test questions

Herhangi bir akademik makaleye sorulabilecek, sistemin farklı yeteneklerini sınayan 5 soru.
Her makale için beklenen cevabın geçtiği sayfayı not edip `questions.example.json` biçiminde soru setine ekliyoruz.

| # | Soru | Question | Neyi sınıyor |
|---|---|---|---|
| 1 | Bu makalenin temel katkısı nedir? | What is the main contribution of this paper? | Özet ve giriş bölümünden genel bilgi çekme |
| 2 | Çalışmada hangi veri seti kullanılmış ve boyutu nedir? | Which dataset is used and how large is it? | Tek bir bölümden somut bilgi (isim, sayı) |
| 3 | Önerilen yöntem hangi adımlardan oluşuyor? | What are the steps of the proposed method? | Birden fazla parçayı birleştirme (sentez) |
| 4 | Önerilen yöntem, karşılaştırılan yöntemlere göre ne kadar iyi sonuç vermiş? | How much better does the proposed method perform than the baselines? | Tablo ve sayısal sonuçları doğru aktarma |
| 5 | Yazarlar çalışmanın hangi sınırlılıklarından bahsediyor? | Which limitations do the authors mention? | Makalenin sonundaki bölümlere erişim |

Kontrol sorusu (makalede cevabı olmayan): **Fransa'nın başkenti neresidir? / What is the capital of France?**
Sistem bu soruya belgeden cevap uydurmamalı; doğrulama sonucu "doğrulandı" çıkmamalı.
