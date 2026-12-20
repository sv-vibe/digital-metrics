# Kāpēc atšķiras P, R, F1 un AP

[English](./why_prf1_differs.md) · [Русский](./why_prf1_differs.ru.md) · **Latviešu**

Precizitāti, pilnīgumu un F1 aprēķina pie izvēlētā sliekšņa. AP aprēķinā izmanto vairākus punktus. Pat ar vienādiem taisnstūriem rezultāti var atšķirties, jo mainās pāru atlase un integrēšana. COCO izmanto 101 pilnīguma vērtību un ne vairāk kā 100 prognozes attēlā katrai klasei. Attēlā ir divi anotēti objekti un trīs prognozes — pareiza (0,9), kļūdaina (0,8) un pareiza (0,7).

![Precizitāte un pilnīgums pie trim sliekšņiem](prf1_operating_points.svg)

[Visas tēmas](README.lv.md)
