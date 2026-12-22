import re

MARKA = {"vauxhall": "Opel", "opel": "Opel", "fiat": "Fiat", "mini": "MINI", "bmw": "BMW", "seat": "SEAT",
         "skoda": "Skoda", "smart": "Smart", "ram": "Dodge", "hummer": "Hummer", "mclaren": "McLaren",
         "rolls-royce": "Rolls-Royce", "gmc": "GMC", "land rover": "Land Rover"}
KASA = (r"\b(sedan|coupe|convertible|hatchback|wagon|suv|minivan|van|cab|crew|extended|regular|club|"
        r"quad|supercab|type-s)\b")
ELLE = {("Fiat", "500 abarth"): "500", ("MINI", "cooper roadster"): "Roadster",
        ("Volkswagen", "golf"): "Golf", ("Volkswagen", "beetle"): "Beetle",
        ("BMW", "activehybrid 5"): "5 Series", ("Hyundai", "sonata hybrid"): "Sonata",
        ("Chevrolet", "malibu hybrid"): "Malibu", ("Mercedes-Benz", "c-class"): "C Class",
        ("Mercedes-Benz", "e-class"): "E Class", ("Mercedes-Benz", "s-class"): "S Class",
        ("Mercedes-Benz", "sl-class"): "SL Class", ("Bentley", "continental supersports conv."): "Continental",
        ("Bentley", "continental gt"): "Continental", ("Bentley", "continental flying spur"): "Flying Spur",
        ("Bugatti", "veyron 16.4"): "Veyron", ("Cadillac", "escalade ext"): "Escalade",
        ("Chevrolet", "corvette zr1"): "Corvette", ("Chevrolet", "corvette ron fellows edition z06"): "Corvette",
        ("Dodge", "challenger srt8"): "Challenger", ("Ferrari", "458 italia"): "458",
        ("Lamborghini", "gallardo lp 570-4 superleggera"): "Gallardo", ("McLaren", "mp4-12c"): "12C",
        ("Jaguar", "xk xkr"): "XKR", ("Chrysler", "300 srt-8"): "300C", ("Hummer", "h3t"): "H3",
        ("Hummer", "h2 sut"): "H2", ("Rolls-Royce", "phantom drophead"): "Phantom",
        ("Land Rover", "range rover"): "Range Rover", ("Land Rover", "lr2"): "Freelander 2"}


def marka(m):
    m = m.strip()
    return MARKA.get(m.lower(), m)


def sade(s):
    return re.sub(r"\s+", " ", re.sub(KASA, " ", s.lower())).strip()


def eslestir(stanford, dvm):
    d = {}
    for m, g in dvm:
        d.setdefault((marka(m).lower(), re.sub(r"[\s-]", "", g.lower())), g)
    r = {}
    for m, g in stanford:
        a = ELLE.get((marka(m), sade(g)), sade(g))
        r[(m, g)] = d.get((marka(m).lower(), re.sub(r"[\s-]", "", a.lower())))
    return r
