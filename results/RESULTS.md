# Results of the run

Images: 50. A hit means the answer contains the expected name or an approved alias.

| Approach | Strict hits | Allowing near-miss spelling |
|---|---|---|
| Retrieval only (top title, no LLaVA) | 47/50 | n/a |
| Baseline LLaVA (image only) | 7/50 | 7/50 |
| RAG (retrieval + LLaVA) | 24/50 | 41/50 |

**RAG against baseline (strict):** RAG only right on 18 images, baseline only right on 1, same on 31. Exact sign test p = 7.6e-05.

**RAG against retrieval only:** LLaVA named the entity where the top title was wrong on 0 images, and failed to name it where the top title was right on 23.

## By retrieval confidence

| Level | Images | Retrieval right | RAG hits | Baseline hits |
|---|---|---|---|---|
| high | 39 | 37 | 20 | 6 |
| low | 11 | 10 | 4 | 1 |
| none | 0 | 0 | 0 | 0 |

## When retrieval was wrong

| Image | Expected | Top retrieved | RAG answer | RAG hit |
|---|---|---|---|---|
| berber_carpet_weaving.jpg | Berber Carpet Weaving | Andean Weaving | The cultural tradition being shown is Andeans weaving. One thing in this picture that supports this tradition is the use of a backstrap weaving loom. | no |
| ramadan.jpg | Ramadan | Whirling Dervishes | The image shows a Sema ceremony, which is a Mevlevian Sufism ritual involving spinning and arms open. | no |
| yoruba_festival_traditions.jpg | Yoruba Festival | Aso Oke | The cultural tradition showcased in the photo is the Aso-Oke, a handwoven textile from the Yorubas in Nigeria. One thing that supports this tradition is the men wears agbadas, which is a flowing gowned with large, wide sleeve. | no |

## RAG misses with correct retrieval

| Image | Expected | RAG answer |
|---|---|---|
| andean_weaving.jpg | Andean Weaving | The cultural tradition showcased in the photo is Andeans weaving. One thing that supports this is the presence of a backstrap weaving loom. |
| aso_oke.jpg | Aso Oke | A woman wearing a colorful dress with a pattern that resembles an agbado, which is a flowing gowned worn by men in Nigeria. |
| batik.jpg | Batik | Batkik (indonesia). The image shows a patterned orange and blue cloth with a flower design, which is consistent with the wax resist textile traditions of Indonesia. |
| ceilidh_gathering.jpg | Ceilidh Gathering | Ceiilidg Gatherings (Scottland) |
| chinese_new_year.jpg | Chinese New Year | The image shows Chinese New Years celebration, as indicated by the red lanterns hanging from the ceiling. |
| diwali.jpg | Diwali | Diwal (Indian) The image shows a row of lit candles, which is a common symbol of the Diwlai festival in India. |
| hanbok.jpg | Hanbok | The cultural tradition being shown is the Hanboks, which are traditional Korean garments. The image supports this tradition by showing a woman wearing a pink Hanboku, which is a short jacket and full skirt, typical of the traditional Korean clothing style. |
| inukshuk.jpg | Inukshuk | Inuit tradition is shown. The image features a stone structure that resembles an Inuk shuk, which is a traditional marker used by the Inuit people in the Arctic region. |
| maasai_beadwork.jpg | Maasai Beadwork | Maaasai culture. The necklace is colorful and has a geometric pattern, which is typical of Maaasi beadwork. |
| moroccan_mint_tea.jpg | Moroccan Mint Tea | Moroccans often serve tea in a silver or metal teakettle, which is placed on a table with small glasses, mint leaves, and a foamy surface. |
| Native_american_powwow.jpg | Native American Powwow | Native Americans are shown in the photo. One thing that supports this is the presence of a large drum with multiple people sitting around it. |
| navratri.jpg | Navratri | The cultural tradition showcased in the photo is the Indian festival of Navratris. One thing that supports this is the presence of colorful Indian clothing worn by the dancers. |
| nowruz.jpg | Nowruz | The cultural tradition displayed in the photo is Nowruzi, an Iranian New Years celebration, as indicated by the Haft Seen table setup. The table is adorned with various items, including a bowl of goldfish and a plate of fruit, which are common elements of the Hapt Seen tradition. |
| Oktoberfest.jpg | Oktoberfest | Oktoberfet (German) Supporting image: Beer tanks, benches, and long dining tables. |
| sami_ga.jpg | Sami Gákti | The cultural tradition showcased in the photo is the Sami people's traditional clothe. One thing that supports this is the bright blue and red wools that are worn by the people in the picture. |
| songkran.jpg | Songkran | The cultural tradition showcased in the photo is the Thai festival of Songkarn, also known as the Thailand New Year. One thing in this photo that supports this tradition is the presence of people participating in water fighters, which is a common activity during the Songkann celebrations. |
| tet_festival.jpg | Tet Festival | The cultural tradition showcased in the photo is the Chinese New Years celebration, as indicated by the presence of a dragon in the scene. |
| thanksgiving.jpg | Thanksgiving | The cultural tradition displayed in the photo is Thanksgving (Unites States). One thing that supports this tradition is the presence of a cornucupia filled with various fruits, vegetables, and nuts. |
| tibetan_monastery_rituals.jpg | Tibetan Monastery Rituals | Tibbetan Monastry Ritual. The image shows a large group of people dressed in marroon robes. |
| turkish_coffee_tradition.jpg | Turkish Coffee | The cultural tradition showcased in the photo is the Morocco's mint tea. This is supported by the presence of a silver teap |
| vesak.jpg | Vesak | The cultural tradition displayed in the photo is Vesakh, a Buddhist holiday celebrated in Sri Lanka. One thing in support of this tradition is the presence of a Buddah statue, which is a common sight during Vesah festivities. |
| whirling_dervishes.jpg | Whirling Dervishes | The cultural tradition showcased in the photo is the Whiriling Dervish ceremony. One thing in support of this tradition is the presence of a man wearing a tall brown felt hat, which is a common attire for the Dervishing dancemasters. |
| yakshagana.jpg | Yakshagana | The cultural tradition showcased in the picture is Yaksha Gana, a folk theater from Karnatka, India. One thing that supports this tradition is the large colorfully decorated wooden head gear worn by the performers. |

Answers that copied prompt wording: 1 (carnival_in_brazil.jpg).

## Before and after

Both runs scored by the same evaluator (accents are now ignored). Besides the reranker and thresholds, the prompts and repair step changed, so this compares two whole pipelines.

| Run | Retrieval top-1 | Baseline hits | RAG hits |
|---|---|---|---|
| Previous | 45/50 | 9/50 | 15/50 |
| This run | 47/50 | 7/50 | 24/50 |

## Near-miss spellings (not in the strict score; 6 generic matches rejected by hand)

| Image | Expected | Approach | Matched text |
|---|---|---|---|
| andean_weaving.jpg | Andean Weaving | RAG | andeans weaving |
| batik.jpg | Batik | RAG | batkik |
| ceilidh_gathering.jpg | Ceilidh Gathering | RAG | ceiilidg gatherings |
| chinese_new_year.jpg | Chinese New Year | RAG | chinese new years |
| diwali.jpg | Diwali | RAG | diwal |
| hanbok.jpg | Hanbok | RAG | hanboks |
| inukshuk.jpg | Inukshuk | RAG | inuk shuk |
| maasai_beadwork.jpg | Maasai Beadwork | RAG | maaasi beadwork |
| navratri.jpg | Navratri | RAG | navratris |
| nowruz.jpg | Nowruz | RAG | nowruzi |
| Oktoberfest.jpg | Oktoberfest | RAG | oktoberfet |
| songkran.jpg | Songkran | RAG | songkarn |
| thanksgiving.jpg | Thanksgiving | RAG | thanksgving |
| tibetan_monastery_rituals.jpg | Tibetan Monastery Rituals | RAG | tibbetan monastry ritual |
| vesak.jpg | Vesak | RAG | vesakh |
| whirling_dervishes.jpg | Whirling Dervishes | RAG | whiriling dervish |
| yakshagana.jpg | Yakshagana | RAG | yaksha gana |

## Every image

| Image | Expected | Top retrieved | Confidence | Baseline hit | RAG hit |
|---|---|---|---|---|---|
| african_tribal_mask.jpg | African Tribal Masks | African Tribal Masks | high | no | yes |
| andean_weaving.jpg | Andean Weaving | Andean Weaving | low | no | no |
| aso_oke.jpg | Aso Oke | Aso Oke | high | no | no |
| awa_odori.jpg | Awa Odori | Awa Odori | low | no | yes |
| batik.jpg | Batik | Batik | high | no | no |
| berber_carpet_weaving.jpg | Berber Carpet Weaving | Andean Weaving | high | no | no |
| buddhist_prayer_flags.jpg | Buddhist Prayer Flags | Buddhist Prayer Flags | high | no | yes |
| candomble.jpg | Candomblé Ritual | Candomblé Ritual | high | no | yes |
| carnival_in_brazil.jpg | Carnival in Brazil | Carnival in Brazil | high | no | yes |
| ceilidh_gathering.jpg | Ceilidh Gathering | Ceilidh Gathering | high | no | no |
| chinese_new_year.jpg | Chinese New Year | Chinese New Year | low | no | no |
| day_of_the_dead.jpg | Day of the Dead | Day of the Dead | low | yes | yes |
| diwali.jpg | Diwali | Diwali | high | no | no |
| eid_al_fitr.jpg | Eid al-Fitr | Eid al-Fitr | low | no | yes |
| fado_music.jpg | Fado Music | Fado Music | low | no | yes |
| greek_orthodox_easter.jpg | Greek Orthodox Easter | Greek Orthodox Easter | high | no | yes |
| hanbok.jpg | Hanbok | Hanbok | high | no | no |
| holi.jpg | Holi Festival | Holi Festival | high | no | yes |
| inukshuk.jpg | Inukshuk | Inukshuk | high | no | no |
| kente_cloth.jpg | Kente Cloth | Kente Cloth | high | no | yes |
| kimono.jpg | Kimono | Kimono | high | yes | yes |
| lavash_bread_tradition.jpg | Lavash Bread | Lavash Bread | high | no | yes |
| ma.jpg | Māori Haka | Māori Haka | high | yes | yes |
| maasai_beadwork.jpg | Maasai Beadwork | Maasai Beadwork | high | no | no |
| mate_sharing.jpg | Mate Sharing | Mate Sharing | high | no | yes |
| moroccan_mint_tea.jpg | Moroccan Mint Tea | Moroccan Mint Tea | high | no | no |
| Native_american_powwow.jpg | Native American Powwow | Native American Powwow | high | no | no |
| navratri.jpg | Navratri | Navratri | high | no | no |
| nowruz.jpg | Nowruz | Nowruz | high | no | no |
| obon_festival.jpg | Obon Festival | Obon Festival | high | no | yes |
| Oktoberfest.jpg | Oktoberfest | Oktoberfest | high | yes | no |
| peking_opera.jpg | Peking Opera | Peking Opera | high | no | yes |
| pho.jpg | Pho | Pho | high | no | yes |
| pierogi.jpg | Pierogi | Pierogi | high | no | yes |
| pysanka_eggs.jpg | Pysanka Eggs | Pysanka Eggs | high | no | yes |
| qiapo.jpg | Qipao | Qipao | high | yes | yes |
| ramadan.jpg | Ramadan | Whirling Dervishes | low | no | no |
| sami_ga.jpg | Sami Gákti | Sami Gákti | low | no | no |
| Sari.jpg | Sari | Sari | high | yes | yes |
| songkran.jpg | Songkran | Songkran | high | no | no |
| tango.jpg | Tango | Tango | high | no | yes |
| tea_ceremony.jpg | Japanese Tea Ceremony | Japanese Tea Ceremony | high | yes | yes |
| tet_festival.jpg | Tet Festival | Tet Festival | low | no | no |
| thanksgiving.jpg | Thanksgiving | Thanksgiving | high | no | no |
| tibetan_monastery_rituals.jpg | Tibetan Monastery Rituals | Tibetan Monastery Rituals | high | no | no |
| turkish_coffee_tradition.jpg | Turkish Coffee | Turkish Coffee | low | no | no |
| vesak.jpg | Vesak | Vesak | high | no | no |
| whirling_dervishes.jpg | Whirling Dervishes | Whirling Dervishes | low | no | no |
| yakshagana.jpg | Yakshagana | Yakshagana | high | no | no |
| yoruba_festival_traditions.jpg | Yoruba Festival | Aso Oke | high | no | no |
