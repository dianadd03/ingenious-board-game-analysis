from pathlib import Path

import cv2 as cv

from detect_color import detect_color, load_template_hues
from extract_board import extract_board
from find_pos_cells import CELL_HALF


# Verificăm interactiv culorile detectate în cele două fotografii auxiliare.
NUME_FOTOGRAFII = ("piese_1.jpg", "piese_2.jpg")
LATURA_PREVIZUALIZARE = 600
DEPLASARI_SAGETI = {
    2424832: (-1, 0),
    2490368: (0, -1),
    2555904: (1, 0),
    2621440: (0, 1),
}


def marcheaza_simbol(imagine, centru_selectat, eticheta, culoare):
    x, y = centru_selectat
    colt_sus_stanga = (x - CELL_HALF, y - CELL_HALF)
    colt_jos_dreapta = (x + CELL_HALF - 1, y + CELL_HALF - 1)
    pozitie_eticheta = (x - CELL_HALF, y - CELL_HALF - 5)
    cv.rectangle(imagine, colt_sus_stanga, colt_jos_dreapta, culoare, 2)
    cv.putText(imagine, eticheta, pozitie_eticheta, cv.FONT_HERSHEY_SIMPLEX,
               0.65, culoare, 2, cv.LINE_AA)


def verifica_fotografia(tabla, nume_fotografie, nuante_sabloane, selectii_confirmate) -> int | None:
    inaltime, latime = tabla.shape[:2]
    fereastra = "Piece color check"
    centru_selectat = None

    def stabileste_centrul(x, y):
        nonlocal centru_selectat
        # Păstrăm centrul suficient de departe de margine pentru un decupaj complet.
        centru_selectat = (
            max(CELL_HALF, min(x, latime - CELL_HALF)),
            max(CELL_HALF, min(y, inaltime - CELL_HALF)),
        )

    def la_click(eveniment, x, y, _flags, _param):
        if eveniment != cv.EVENT_LBUTTONDOWN:
            return
        if not (0 <= x < LATURA_PREVIZUALIZARE and 0 <= y < LATURA_PREVIZUALIZARE):
            return
        # Transforma coordonatele din previzualizare in pixeli pe tabla.
        stabileste_centrul(
            round((x + 0.5) * latime / LATURA_PREVIZUALIZARE - 0.5),
            round((y + 0.5) * inaltime / LATURA_PREVIZUALIZARE - 0.5),
        )

    cv.namedWindow(fereastra, cv.WINDOW_AUTOSIZE)
    cv.setMouseCallback(fereastra, la_click)
    font = cv.FONT_HERSHEY_SIMPLEX
    dimensiuni_afisare = (LATURA_PREVIZUALIZARE, LATURA_PREVIZUALIZARE)
    instructiuni = (
        nume_fotografie,
        "Click a symbol.",
        "Arrows: move 1 pixel",
        "Enter: keep box",
        "1 / 2: switch photo",
        "Esc: close",
    )

    while True:
        tabla_marcata = tabla.copy()
        for centru, eticheta in selectii_confirmate:
            marcheaza_simbol(tabla_marcata, centru, eticheta, (50, 220, 80))

        decupaj, eticheta = None, "?"
        if centru_selectat is not None:
            x, y = centru_selectat
            # Detectăm culoarea pe tabla rectificată, înainte de redimensionarea pentru afișare.
            decupaj = tabla[y - CELL_HALF:y + CELL_HALF, x - CELL_HALF:x + CELL_HALF]
            eticheta = detect_color(decupaj, nuante_sabloane) or "?"
            marcheaza_simbol(tabla_marcata, centru_selectat, eticheta, (20, 170, 225))

        vedere_generala = cv.resize(tabla_marcata, dimensiuni_afisare, interpolation=cv.INTER_AREA)
        panou = cv.copyMakeBorder(vedere_generala, 0, 0, 0, 220, cv.BORDER_CONSTANT,
                                 value=(28, 28, 28))
        for numar_rand, text_rand in enumerate(instructiuni):
            cv.putText(panou, text_rand, (615, 30 + 28 * numar_rand), font,
                       0.50, (240, 240, 240), 1, cv.LINE_AA)

        if decupaj is not None:
            detaliu = cv.resize(decupaj, (180, 180), interpolation=cv.INTER_NEAREST)
            panou[215:395, 620:800] = detaliu
            cv.putText(panou, f"Color: {eticheta}  {centru_selectat}", (615, 423), font,
                       0.49, (20, 170, 225), 1, cv.LINE_AA)

        cv.imshow(fereastra, panou)
        # Confirmăm selecția afișată doar dacă un clic nou nu a schimbat centrul.
        centru_afisat = centru_selectat
        tasta = cv.waitKeyEx(25)
        if tasta == 27 or cv.getWindowProperty(fereastra, cv.WND_PROP_VISIBLE) < 1:
            return None
        match tasta:
            case _ if tasta in (ord("1"), ord("2")):
                return tasta - ord("1")
            case 10 | 13 if centru_afisat is not None and centru_selectat == centru_afisat:
                selectii_confirmate.append((centru_afisat, eticheta))
                print(f"{nume_fotografie} {centru_afisat}: {eticheta}")
                centru_selectat = None
            case _ if centru_selectat is not None and tasta in DEPLASARI_SAGETI:
                deplasare_x, deplasare_y = DEPLASARI_SAGETI[tasta]
                x, y = centru_selectat
                stabileste_centrul(x + deplasare_x, y + deplasare_y)


def main():
    director_script = Path(__file__).resolve().parent
    nuante_sabloane = load_template_hues(director_script / "templates")
    if nuante_sabloane is None:
        return

    table_rectificate = []
    for nume_fotografie in NUME_FOTOGRAFII:
        imagine = cv.imread(str(director_script / "imagini_auxiliare" / nume_fotografie))
        if imagine is None:
            print(f"Could not read {nume_fotografie}")
            return
        tabla = extract_board(imagine)
        if tabla is None:
            return
        table_rectificate.append(tabla)

    # Fiecare fotografie își păstrează selecțiile când comutăm între ele.
    selectii_confirmate = [[], []]
    indice_fotografie = 0
    try:
        while indice_fotografie is not None:
            indice_fotografie = verifica_fotografia(
                table_rectificate[indice_fotografie],
                NUME_FOTOGRAFII[indice_fotografie],
                nuante_sabloane,
                selectii_confirmate[indice_fotografie],
            )
    finally:
        cv.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except cv.error as eroare:
        raise SystemExit(f"Eroare OpenCV la verificarea culorilor: {eroare}") from None
    except OSError as eroare:
        raise SystemExit(f"Eroare de fisier la verificarea culorilor: {eroare}") from None
