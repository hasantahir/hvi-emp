"""Bibliographic registry for the published data the framework is checked against.

Every literature value in :mod:`hvi_emp.validation` names one or more keys from
:data:`REFERENCES`. A key resolves to a full citation and, where one exists, a
DOI. The DOIs below were looked up in the Crossref registry (Dec 2026) and
match the journal, volume and first page quoted in ``validation.py``; entries
without a DOI (books, a technical report) carry an ISBN or report number
instead, and say so.

Add a reference here before citing it in a check: ``tests/test_references.py``
fails if a check names a key that is missing, or if a DOI is malformed.

    >>> from hvi_emp.references import REFERENCES, doi_url
    >>> doi_url("close2013")
    'https://doi.org/10.1063/1.4819777'
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["Reference", "REFERENCES", "doi_url", "cite", "bibtex",
           "DOI_PATTERN"]

#: Crossref's recommended pattern for modern DOIs.
DOI_PATTERN = re.compile(r"^10\.\d{4,9}/[-._;()/:A-Za-z0-9]+$")


@dataclass(frozen=True)
class Reference:
    """One published source."""
    authors: str
    year: int
    title: str
    venue: str
    doi: str = ""
    #: ISBN, report number or URL for sources without a DOI.
    other_id: str = ""
    note: str = ""

    def short(self) -> str:
        first = self.authors.split(",")[0].split(" and ")[0].strip()
        first = first.split()[-1] if first else first   # surname
        etal = " et al." if ("," in self.authors or " and " in self.authors) else ""
        return f"{first}{etal} ({self.year or 'n.d.'})"

    def full(self) -> str:
        tail = f" doi:{self.doi}" if self.doi else (
            f" {self.other_id}" if self.other_id else "")
        return f"{self.authors} ({self.year or 'n.d.'}). {self.title}. {self.venue}.{tail}"


REFERENCES: dict[str, Reference] = {
    # ---- equation of state / shock thresholds -------------------------------
    "vinet1987": Reference(
        "P. Vinet, J. Ferrante, J. R. Smith and J. H. Rose", 1987,
        "Compressibility of solids",
        "J. Geophys. Res. 92(B9), 9319-9325",
        doi="10.1029/JB092iB09p09319"),
    "ahrens1972": Reference(
        "T. J. Ahrens and J. D. O'Keefe", 1972,
        "Shock melting and vaporization of lunar rocks and minerals",
        "The Moon 4, 214-249",
        doi="10.1007/BF00562927"),
    "melosh1989": Reference(
        "H. J. Melosh", 1989,
        "Impact Cratering: A Geologic Process",
        "Oxford University Press, New York (Table 5.2)",
        other_id="ISBN 0-19-504284-0",
        note="book; no DOI for the 1989 edition"),
    "pierazzo1997": Reference(
        "E. Pierazzo, A. M. Vickery and H. J. Melosh", 1997,
        "A reevaluation of impact melt production",
        "Icarus 127, 408-423",
        doi="10.1006/icar.1997.5713"),
    "crc": Reference(
        "CRC", 0,
        "CRC Handbook of Chemistry and Physics",
        "CRC Press, Boca Raton",
        note="cohesive / sublimation energies. EDITION NOT YET RECORDED: "
             "confirm which edition conf/materials/*.yaml took its values "
             "from and fill in year and ISBN"),
    # ---- impact plasma and RF emission --------------------------------------
    "close2013": Reference(
        "S. Close, I. Linscott, N. Lee, C. Johnson, D. Strauss, A. Goel, "
        "A. Fletcher, D. Lauben, R. Srama, S. Mocker, S. Bugiel and "
        "E. Grün", 2013,
        "Detection of electromagnetic pulses produced by hypervelocity "
        "micro particle impact plasmas",
        "Phys. Plasmas 20, 092102",
        doi="10.1063/1.4819777"),
    "fletcher_close2017": Reference(
        "A. C. Fletcher and S. Close", 2017,
        "Particle-in-cell simulations of an RF emission mechanism associated "
        "with hypervelocity impact plasmas",
        "Phys. Plasmas 24, 053102",
        doi="10.1063/1.4980833"),
    "fletcher2021": Reference(
        "A. C. Fletcher", 2021,
        "Characterizing Electromagnetic Pulses from Hypervelocity Impact "
        "Plasmas",
        "U.S. Naval Research Laboratory Memorandum Report",
        other_id="NRL/MR/6757--20-10,138",
        note="technical report; no DOI"),
    "mcbride1999": Reference(
        "N. McBride and J. A. M. McDonnell", 1999,
        "Meteoroid impacts on spacecraft: sporadics, streams, and the 1999 "
        "Leonids",
        "Planet. Space Sci. 47, 1005-1013",
        doi="10.1016/S0032-0633(99)00023-9"),
    "ratcliff1997": Reference(
        "P. R. Ratcliff, M. Reber, M. J. Cole, T. W. Murphy and K. Tsembelis",
        1997,
        "Velocity thresholds for impact plasma production",
        "Adv. Space Res. 20(8), 1471-1476",
        doi="10.1016/S0273-1177(97)00419-5"),
    "bianchi1984": Reference(
        "R. Bianchi, F. Capaccioni, P. Cerroni, M. Coradini, E. Flamini, "
        "P. Hurren, G. Martelli and P. N. Smith", 1984,
        "Radiofrequency emissions observed during macroscopic hypervelocity "
        "impact experiments",
        "Nature 308, 830-832",
        doi="10.1038/308830a0"),
    "jean_rollins1970": Reference(
        "B. Jean and T. L. Rollins", 1970,
        "Radiation from hypervelocity impact generated plasma",
        "AIAA J. 8(10), 1742-1748",
        doi="10.2514/3.5984"),
    # ---- scattering --------------------------------------------------------
    "tishkovets2011": Reference(
        "V. P. Tishkovets, E. V. Petrova and M. I. Mishchenko", 2011,
        "Scattering of electromagnetic waves by ensembles of particles and "
        "discrete random media",
        "J. Quant. Spectrosc. Radiat. Transf. 112, 2095-2127",
        doi="10.1016/j.jqsrt.2011.04.010"),
    "bohren_huffman1983": Reference(
        "C. F. Bohren and D. R. Huffman", 1983,
        "Absorption and Scattering of Light by Small Particles",
        "Wiley, New York (Ch. 5)",
        doi="10.1002/9783527618156",
        note="DOI is Wiley-VCH's 1998 reissue of the 1983 text"),
}


def doi_url(key: str) -> str:
    """``https://doi.org/...`` for a key, or ``""`` when it has no DOI."""
    ref = REFERENCES[key]
    return f"https://doi.org/{ref.doi}" if ref.doi else ""


def cite(*keys: str) -> str:
    """Short in-text citation, e.g. ``"Close et al. (2013); Melosh (1989)"``."""
    return "; ".join(REFERENCES[k].short() for k in keys)


def bibtex(key: str) -> str:
    """A minimal BibTeX entry, enough for a paper's reference list."""
    r = REFERENCES[key]
    kind = "article"
    if r.other_id.startswith("ISBN"):
        kind = "book"
    elif r.other_id.startswith("NRL"):
        kind = "techreport"
    authors = r.authors.replace(", and ", " and ").replace(", ", " and ")
    fields = [f"  author = {{{authors}}}", f"  year = {{{r.year}}}",
              f"  title = {{{{{r.title}}}}}"]
    venue_field = {"article": "journal", "book": "publisher",
                   "techreport": "institution"}[kind]
    fields.append(f"  {venue_field} = {{{r.venue}}}")
    if r.doi:
        fields.append(f"  doi = {{{r.doi}}}")
    if r.other_id.startswith("ISBN"):
        fields.append(f"  isbn = {{{r.other_id[5:]}}}")
    elif r.other_id:
        fields.append(f"  number = {{{r.other_id}}}")
    return f"@{kind}{{{key},\n" + ",\n".join(fields) + "\n}"
