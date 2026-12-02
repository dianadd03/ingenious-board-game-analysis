import json
from pathlib import Path

import cv2 as cv

from extract_board import extract_board
from find_pos_cells import CELL_HALF, extract_cells


# True extrage șabloanele P și B. False calibrează tabla din cele șase ancore.
SELECTEAZA_DOAR_PB = False
SIMBOLURI_FIXE = ("TL", "TR", "L", "R", "BL", "BR")
PERECHI_OPUSE = (("TL", "BR"), ("TR", "BL"), ("L", "R"))
CULORI_DIN_ANCORE = {"TL": "R", "TR": "G", "BL": "Y", "BR": "O"}
FACTOR_MARIRE = 3
DIMENSIUNE_FEREASTRA = 600
DEPLASARI_SAGETI = {
    2424832: (-1, 0),
    2490368: (0, -1),
    2555904: (1, 0),
    2621440: (0, 1),
}


def selecteaza_centre(tabla, simboluri=SIMBOLURI_FIXE):
    inaltime, latime = tabla.shape[:2]
    latura_decupaj = DIMENSIUNE_FEREASTRA // FACTOR_MARIRE
    dimensiuni_afisare = (DIMENSIUNE_FEREASTRA, DIMENSIUNE_FEREASTRA)
    vedere_generala = cv.resize(tabla, dimensiuni_afisare, interpolation=cv.INTER_AREA)
    fereastra = "Fixed cell calibration"
    culoare = (20, 170, 225)
    centre = {}
    centru_selectat = None
    origine_decupaj = None

    def stabileste_centrul(x, y):
        nonlocal centru_selectat
        centru_selectat = (
            max(CELL_HALF, min(x, latime - CELL_HALF)),
            max(CELL_HALF, min(y, inaltime - CELL_HALF)),
        )

    def la_click(eveniment, x, y, _flags, _param):
        nonlocal origine_decupaj
        if eveniment != cv.EVENT_LBUTTONDOWN:
            return
        # Primul clic deschide zona mărită. Următoarele ajustează centrul în acea zonă.
        if origine_decupaj is None:
            stabileste_centrul(
                round((x + 0.5) * latime / DIMENSIUNE_FEREASTRA - 0.5),
                round((y + 0.5) * inaltime / DIMENSIUNE_FEREASTRA - 0.5),
            )
            centru_x, centru_y = centru_selectat
            origine_decupaj = (
                max(0, min(centru_x - latura_decupaj // 2, latime - latura_decupaj)),
                max(0, min(centru_y - latura_decupaj // 2, inaltime - latura_decupaj)),
            )
        else:
            origine_x, origine_y = origine_decupaj
            stabileste_centrul(origine_x + x // FACTOR_MARIRE, origine_y + y // FACTOR_MARIRE)

    cv.namedWindow(fereastra, cv.WINDOW_AUTOSIZE)
    try:
        cv.setMouseCallback(fereastra, la_click)
        for simbol in simboluri:
            centru_selectat, origine_decupaj = None, None
            while True:
                if origine_decupaj is None:
                    previzualizare = vedere_generala.copy()
                    mesaj = f"{simbol} | Click the center of the symbol"
                else:
                    origine_x, origine_y = origine_decupaj
                    decupaj = tabla[
                        origine_y:origine_y + latura_decupaj,
                        origine_x:origine_x + latura_decupaj,
                    ]
                    previzualizare = cv.resize(decupaj, dimensiuni_afisare, interpolation=cv.INTER_NEAREST)
                    centru_x, centru_y = centru_selectat
                    x = (centru_x - origine_x) * FACTOR_MARIRE
                    y = (centru_y - origine_y) * FACTOR_MARIRE
                    jumatate_latura = CELL_HALF * FACTOR_MARIRE
                    cv.rectangle(previzualizare, (x - jumatate_latura, y - jumatate_latura),
                                 (x + jumatate_latura - 1, y + jumatate_latura - 1), culoare, 1)
                    cv.drawMarker(previzualizare, (x + 1, y + 1), culoare, cv.MARKER_CROSS, 17, 1)
                    mesaj = f"{simbol} {centru_selectat} | Arrows: 1 px | Enter: confirm | R: reset"

                cv.rectangle(previzualizare, (0, 0), (DIMENSIUNE_FEREASTRA - 1, 28), (35, 35, 35), cv.FILLED)
                cv.putText(previzualizare, mesaj, (12, 19), cv.FONT_HERSHEY_SIMPLEX,
                           0.5, (245, 245, 245), 1, cv.LINE_AA)
                cv.imshow(fereastra, previzualizare)
                tasta = cv.waitKeyEx(30)
                if tasta == 27 or cv.getWindowProperty(fereastra, cv.WND_PROP_VISIBLE) < 1:
                    return None
                match tasta:
                    case _ if tasta == ord("r"):
                        centru_selectat, origine_decupaj = None, None
                    case 10 | 13 if centru_selectat is not None:
                        centre[simbol] = centru_selectat
                        break
                    case _ if centru_selectat is not None and tasta in DEPLASARI_SAGETI:
                        deplasare_x, deplasare_y = DEPLASARI_SAGETI[tasta]
                        origine_x, origine_y = origine_decupaj
                        centru_x, centru_y = centru_selectat
                        stabileste_centrul(
                            max(origine_x, min(centru_x + deplasare_x, origine_x + latura_decupaj - 1)),
                            max(origine_y, min(centru_y + deplasare_y, origine_y + latura_decupaj - 1)),
                        )
    finally:
        cv.destroyAllWindows()

    return centre


def dreptunghiuri_din_centre(
    centre: dict[str, tuple[float, float]],
) -> dict[str, tuple[int, int, int, int]]:
    return {
        simbol: (round(x) - CELL_HALF, round(y) - CELL_HALF,
                 round(x) + CELL_HALF, round(y) + CELL_HALF)
        for simbol, (x, y) in centre.items()
    }


def salveaza_sabloane(tabla, dreptunghiuri, director_script):
    director_sabloane = director_script / "templates"
    director_sabloane.mkdir(exist_ok=True)
    for culoare, decupaj in extract_cells(tabla, dreptunghiuri).items():
        cale = director_sabloane / f"{culoare}.png"
        if not cv.imwrite(str(cale), decupaj):
            raise OSError(f"Nu s-a putut salva {cale}")


def salveaza_calibrarea(tabla, centre, director_script, sursa):
    # Estimăm C43 ca media mijloacelor dintre perechile de ancore opuse.
    mijloace = {
        f"{primul}-{al_doilea}": tuple(
            (inceput + sfarsit) / 2
            for inceput, sfarsit in zip(centre[primul], centre[al_doilea])
        )
        for primul, al_doilea in PERECHI_OPUSE
    }
    centru_x, centru_y = (
        sum(coordonate) / len(mijloace)
        for coordonate in zip(*mijloace.values())
    )

    # Sus si jos sunt 5 pasi intre ancore. Pe randul central sunt 10.
    pasi_orizontali = [
        (centre["TR"][0] - centre["TL"][0]) / 5,
        (centre["BR"][0] - centre["BL"][0]) / 5,
        (centre["R"][0] - centre["L"][0]) / 10,
    ]
    # Intre randul de sus si cel de jos sunt 10 pasi.
    pasi_verticali = [
        (centre["BL"][1] - centre["TL"][1]) / 10,
        (centre["BR"][1] - centre["TR"][1]) / 10,
    ]
    if min(pasi_orizontali + pasi_verticali) <= 0:
        print("Check the order of the selected fixed cells.")
        return

    imagine_marcata = tabla.copy()
    dreptunghiuri = dreptunghiuri_din_centre(centre)
    culoare = (20, 170, 225)
    for simbol, (stanga_decupaj, sus_decupaj, dreapta_decupaj, jos_decupaj) in dreptunghiuri.items():
        x, y = centre[simbol]
        cv.rectangle(imagine_marcata, (stanga_decupaj, sus_decupaj), (dreapta_decupaj - 1, jos_decupaj - 1), culoare, 2)
        cv.drawMarker(imagine_marcata, (x, y), culoare, cv.MARKER_CROSS, 13, 1)
        cv.putText(imagine_marcata, f"{simbol} ({x}, {y})", (stanga_decupaj, sus_decupaj - 6),
                   cv.FONT_HERSHEY_SIMPLEX, 0.5, culoare, 1, cv.LINE_AA)
    cv.drawMarker(imagine_marcata, (round(centru_x), round(centru_y)), (50, 220, 80), cv.MARKER_CROSS, 15, 2)

    inaltime, latime = tabla.shape[:2]
    # get_cell_boxes() folosește centrele și distanțele medii dintre celule.
    calibrare = {
        "source": sursa.as_posix(),
        "method": "manual",
        "board_size": [latime, inaltime],
        "boxes": dreptunghiuri,
        "raw_centers": centre,
        "centers": {**centre, "C43": (centru_x, centru_y)},
        "midpoints": mijloace,
        "step_x": sum(pasi_orizontali) / len(pasi_orizontali),
        "step_y": sum(pasi_verticali) / len(pasi_verticali),
    }
    cale_previzualizare = director_script / "grid_calibration.png"
    cale_json = director_script / "grid_calibration.json"
    if not cv.imwrite(str(cale_previzualizare), imagine_marcata):
        raise OSError(f"Nu s-a putut salva {cale_previzualizare}")
    dreptunghiuri_sabloane = {
        culoare: dreptunghiuri[simbol]
        for simbol, culoare in CULORI_DIN_ANCORE.items()
    }
    salveaza_sabloane(tabla, dreptunghiuri_sabloane, director_script)
    cale_json.write_text(json.dumps(calibrare, indent=2) + "\n", encoding="utf-8")

    print(f"C43: ({centru_x:.2f}, {centru_y:.2f})")
    print(f"Saved {cale_previzualizare.name}, {cale_json.name}, and templates.")


def main():
    director_script = Path(__file__).resolve().parent
    nume_imagine = "piese_1.jpg" if SELECTEAZA_DOAR_PB else "tabla_joc_1.jpg"
    sursa = Path("imagini_auxiliare") / nume_imagine
    imagine = cv.imread(str(director_script / sursa))
    if imagine is None:
        print(f"Could not read {sursa}")
        return

    tabla = extract_board(imagine)
    if tabla is None:
        return

    simboluri = ("P", "B") if SELECTEAZA_DOAR_PB else SIMBOLURI_FIXE
    centre = selecteaza_centre(tabla, simboluri)
    if centre is None:
        return

    if SELECTEAZA_DOAR_PB:
        salveaza_sabloane(tabla, dreptunghiuri_din_centre(centre), director_script)
        print(f"Saved P.png at {centre['P']} and B.png at {centre['B']}.")
    else:
        salveaza_calibrarea(tabla, centre, director_script, sursa)


if __name__ == "__main__":
    try:
        main()
    except cv.error as eroare:
        raise SystemExit(f"Eroare OpenCV la calibrare: {eroare}") from None
    except OSError as eroare:
        raise SystemExit(f"Eroare de fisier la calibrare: {eroare}") from None
