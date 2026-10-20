"""Generate configs/entities.yaml: Part B positives, matched controls (>=3 per positive) and case-study firms.

Matching rule (fixed before outcome-linked scoring): same regulator jurisdiction, same institution type, and the
closest available size tier; controls are not positives, not case-study firms, and are distinct across positives.
Size information is collected later from Wikipedia article infoboxes (src/data/sizes.py) and reported.
"""
import yaml

from src.utils import CONFIGS

P = "positive"
C = "control"
S = "case_study"
# id, name, role, case_or_matched_to, region, type, gdelt_name, domains
ROWS = [
    # ---------------- US / SEC (asset managers)
    ("bny_mellon_im", "BNY Mellon Investment Management", P, "sec_bny_mellon", "US", "asset_manager", '"BNY Mellon"', ["bnymellonim.com", "im.bnymellon.com", "bnymellon.com"]),
    ("gsam", "Goldman Sachs Asset Management", P, "sec_gsam", "US", "asset_manager", '"Goldman Sachs"', ["gsam.com", "am.gs.com"]),
    ("dws", "DWS Group", P, "sec_dws", "US", "asset_manager", '"DWS" (Deutsche OR fund OR asset OR investment)', ["dws.com"]),
    ("wisdomtree", "WisdomTree", P, "sec_wisdomtree", "US", "asset_manager", '"WisdomTree"', ["wisdomtree.com"]),
    ("invesco", "Invesco", P, "sec_invesco", "US", "asset_manager", '"Invesco"', ["invesco.com"]),
    ("fidelity", "Fidelity Investments", C, "bny_mellon_im", "US", "asset_manager", '"Fidelity Investments"', ["fidelity.com"]),
    ("ssga", "State Street Global Advisors", C, "bny_mellon_im", "US", "asset_manager", '"State Street"', ["ssga.com"]),
    ("capital_group", "Capital Group", C, "bny_mellon_im", "US", "asset_manager", '"Capital Group"', ["capitalgroup.com"]),
    ("msim", "Morgan Stanley Investment Management", C, "gsam", "US", "asset_manager", '"Morgan Stanley"', ["morganstanley.com"]),
    ("pimco", "PIMCO", C, "gsam", "US", "asset_manager", '"PIMCO"', ["pimco.com"]),
    ("nuveen", "Nuveen", C, "gsam", "US", "asset_manager", '"Nuveen"', ["nuveen.com"]),
    ("amundi", "Amundi", C, "dws", "US", "asset_manager", '"Amundi"', ["amundi.com"]),
    ("schroders", "Schroders", C, "dws", "US", "asset_manager", '"Schroders"', ["schroders.com"]),
    ("allianz_gi", "Allianz Global Investors", C, "dws", "US", "asset_manager", '"Allianz Global Investors"', ["allianzgi.com"]),
    ("t_rowe", "T. Rowe Price", C, "invesco", "US", "asset_manager", '"T. Rowe Price"', ["troweprice.com"]),
    ("franklin", "Franklin Templeton", C, "invesco", "US", "asset_manager", '"Franklin Templeton"', ["franklintempleton.com"]),
    ("federated_hermes", "Federated Hermes", C, "invesco", "US", "asset_manager", '"Federated Hermes"', ["federatedhermes.com", "hermes-investment.com"]),
    ("vaneck", "VanEck", C, "wisdomtree", "US", "asset_manager", '"VanEck"', ["vaneck.com"]),
    ("global_x", "Global X ETFs", C, "wisdomtree", "US", "asset_manager", '"Global X"', ["globalxetfs.com"]),
    ("proshares", "ProShares", C, "wisdomtree", "US", "asset_manager", '"ProShares"', ["proshares.com"]),
    # ---------------- UK / ASA (banks)
    ("hsbc_uk", "HSBC UK", P, "asa_hsbc", "UK", "bank", '"HSBC"', ["hsbc.co.uk", "hsbc.com"]),
    ("barclays", "Barclays", C, "hsbc_uk", "UK", "bank", '"Barclays"', ["home.barclays", "barclays.co.uk"]),
    ("lloyds", "Lloyds Banking Group", C, "hsbc_uk", "UK", "bank", '"Lloyds Banking"', ["lloydsbankinggroup.com"]),
    ("natwest", "NatWest Group", C, "hsbc_uk", "UK", "bank", '"NatWest"', ["natwestgroup.com"]),
    ("santander_uk", "Santander UK", C, "hsbc_uk", "UK", "bank", '"Santander UK"', ["santander.co.uk"]),
    # ---------------- NL / RCC (banks)
    ("ing", "ING Group", P, "rcc_ing", "NL", "bank", '"ING Groep" OR "ING Group" OR "ING Bank"', ["ing.com"]),
    ("abn_amro", "ABN AMRO", C, "ing", "NL", "bank", '"ABN AMRO"', ["abnamro.com"]),
    ("rabobank", "Rabobank", C, "ing", "NL", "bank", '"Rabobank"', ["rabobank.com"]),
    ("volksbank", "de Volksbank", C, "ing", "NL", "bank", '"Volksbank" OR "SNS Bank"', ["devolksbank.nl"]),
    # ---------------- AU / ASIC (super funds, fund managers, trustees)
    ("mercer_super", "Mercer Super", P, "asic_mercer", "AU", "superannuation_fund", '"Mercer" (super OR superannuation)', ["mercersuper.com.au", "mercer.com.au"]),
    ("amp", "AMP", C, "mercer_super", "AU", "superannuation_fund", '"AMP" (super OR superannuation OR wealth)', ["amp.com.au"]),
    ("cfs", "Colonial First State", C, "mercer_super", "AU", "superannuation_fund", '"Colonial First State"', ["cfs.com.au"]),
    ("mlc", "MLC", C, "mercer_super", "AU", "superannuation_fund", '"MLC" (super OR superannuation OR wealth)', ["mlc.com.au"]),
    ("vanguard_au", "Vanguard Investments Australia", P, "asic_vanguard", "AU", "asset_manager", '"Vanguard" Australia', ["vanguard.com.au"]),
    ("betashares", "BetaShares", C, "vanguard_au", "AU", "asset_manager", '"BetaShares" OR "Betashares"', ["betashares.com.au"]),
    ("magellan", "Magellan Financial Group", C, "vanguard_au", "AU", "asset_manager", '"Magellan Financial" OR "Magellan Asset"', ["magellangroup.com.au"]),
    ("macquarie_am", "Macquarie Asset Management", C, "vanguard_au", "AU", "asset_manager", '"Macquarie Asset Management"', ["mam.macquarie.com", "macquarie.com"]),
    ("active_super", "Active Super", P, "asic_active_super", "AU", "superannuation_fund", '"Active Super"', ["activesuper.com.au"]),
    ("ngs_super", "NGS Super", C, "active_super", "AU", "superannuation_fund", '"NGS Super"', ["ngssuper.com.au"]),
    ("legalsuper", "Legalsuper", C, "active_super", "AU", "superannuation_fund", '"Legalsuper" OR "legal super"', ["legalsuper.com.au"]),
    ("caresuper", "CareSuper", C, "active_super", "AU", "superannuation_fund", '"CareSuper"', ["caresuper.com.au"]),
    ("future_super", "Future Super", P, "asic_future_super", "AU", "superannuation_fund", '"Future Super"', ["futuresuper.com.au"]),
    ("australian_ethical", "Australian Ethical", C, "future_super", "AU", "superannuation_fund", '"Australian Ethical"', ["australianethical.com.au"]),
    ("verve_super", "Verve Super", C, "future_super", "AU", "superannuation_fund", '"Verve Super"', ["vervesuper.com.au"]),
    ("hostplus", "Hostplus", C, "future_super", "AU", "superannuation_fund", '"Hostplus"', ["hostplus.com.au"]),
    ("diversa", "Diversa (Cruelty Free Super)", P, "asic_diversa", "AU", "superannuation_trustee", '"Diversa" OR "Cruelty Free Super"', ["crueltyfreesuper.com.au", "diversa.com.au"]),
    ("netwealth", "Netwealth", C, "diversa", "AU", "superannuation_trustee", '"Netwealth"', ["netwealth.com.au"]),
    ("hub24", "HUB24", C, "diversa", "AU", "superannuation_trustee", '"HUB24"', ["hub24.com.au"]),
    ("praemium", "Praemium", C, "diversa", "AU", "superannuation_trustee", '"Praemium"', ["praemium.com", "praemium.com.au"]),
    ("morningstar_au", "Morningstar Australasia", P, "asic_morningstar", "AU", "asset_manager", '"Morningstar" Australia', ["morningstarinvestments.com.au", "morningstar.com.au"]),
    ("russell_au", "Russell Investments", C, "morningstar_au", "AU", "asset_manager", '"Russell Investments"', ["russellinvestments.com"]),
    ("pendal", "Pendal Group", C, "morningstar_au", "AU", "asset_manager", '"Pendal"', ["pendalgroup.com"]),
    ("perpetual", "Perpetual", C, "morningstar_au", "AU", "asset_manager", '"Perpetual" (asset OR fund OR investment)', ["perpetual.com.au"]),
    ("northern_trust_au", "Northern Trust Asset Management (Australia)", P, "asic_northern_trust", "AU", "asset_manager", '"Northern Trust"', ["northerntrust.com"]),
    ("dimensional", "Dimensional Fund Advisors", C, "northern_trust_au", "AU", "asset_manager", '"Dimensional Fund"', ["dimensional.com"]),
    ("lazard_am", "Lazard Asset Management", C, "northern_trust_au", "AU", "asset_manager", '"Lazard Asset Management"', ["lazardassetmanagement.com"]),
    ("ausbil", "Ausbil Investment Management", C, "northern_trust_au", "AU", "asset_manager", '"Ausbil"', ["ausbil.com.au"]),
    ("melbourne_securities", "Melbourne Securities", P, "asic_melbourne_securities", "AU", "trustee_responsible_entity", '"Melbourne Securities"', ["melbournesecurities.com.au", "msc.group"]),
    ("sandhurst", "Sandhurst Trustees", C, "melbourne_securities", "AU", "trustee_responsible_entity", '"Sandhurst Trustees"', ["sandhursttrustees.com.au"]),
    ("one_investment", "One Investment Group", C, "melbourne_securities", "AU", "trustee_responsible_entity", '"One Investment Group" OR "One Managed Investment Funds"', ["oneinvestment.com.au"]),
    ("certane", "Certane", C, "melbourne_securities", "AU", "trustee_responsible_entity", '"Certane"', ["certane.com"]),
    ("hesta", "HESTA", P, "asic_hesta", "AU", "superannuation_fund", '"HESTA"', ["hesta.com.au"]),
    ("australiansuper", "AustralianSuper", C, "hesta", "AU", "superannuation_fund", '"AustralianSuper"', ["australiansuper.com"]),
    ("aware_super", "Aware Super", C, "hesta", "AU", "superannuation_fund", '"Aware Super"', ["aware.com.au"]),
    ("cbus", "Cbus Super", C, "hesta", "AU", "superannuation_fund", '"Cbus"', ["cbussuper.com.au"]),
    ("prime_super", "Prime Super", P, "asic_prime_super", "AU", "superannuation_fund", '"Prime Super"', ["primesuper.com.au"]),
    ("twusuper", "TWUSUPER", C, "prime_super", "AU", "superannuation_fund", '"TWUSUPER" OR "TWU Super"', ["twusuper.com.au"]),
    ("spirit_super", "Spirit Super", C, "prime_super", "AU", "superannuation_fund", '"Spirit Super"', ["spiritsuper.com.au"]),
    ("vision_super", "Vision Super", C, "prime_super", "AU", "superannuation_fund", '"Vision Super"', ["visionsuper.com.au"]),
    ("fiducian", "Fiducian Group", P, "asic_fiducian", "AU", "asset_manager", '"Fiducian"', ["fiducian.com.au"]),
    ("centrepoint", "Centrepoint Alliance", C, "fiducian", "AU", "asset_manager", '"Centrepoint Alliance"', ["centrepointalliance.com.au"]),
    ("clime", "Clime Investment Management", C, "fiducian", "AU", "asset_manager", '"Clime Investment"', ["clime.com.au"]),
    ("australian_unity", "Australian Unity", C, "fiducian", "AU", "asset_manager", '"Australian Unity"', ["australianunity.com.au"]),
    # ---------------- case-study firms (pilot) - descriptive evidence cards only
    ("deutsche_bank", "Deutsche Bank", S, None, "DE", "bank", '"Deutsche Bank"', ["db.com"]),
    ("jpmorgan", "JPMorgan Chase", S, None, "US", "bank", '"JPMorgan"', ["jpmorganchase.com"]),
    ("nubank", "Nubank", S, None, "BR", "bank", '"Nubank" OR "Nu Holdings"', ["nubank.com.br", "international.nubank.com.br"]),
    ("revolut", "Revolut", S, None, "UK", "bank", '"Revolut"', ["revolut.com"]),
    ("triodos", "Triodos Bank", S, None, "NL", "bank", '"Triodos"', ["triodos.com"]),
    ("amalgamated", "Amalgamated Bank", S, None, "US", "bank", '"Amalgamated Bank"', ["amalgamatedbank.com"]),
]

WIKI = {  # candidate English Wikipedia article titles (first one with a capture in the window is used)
    "bny_mellon_im": ["BNY_Mellon_Investment_Management", "BNY_Mellon"], "gsam": ["Goldman_Sachs_Asset_Management", "Goldman_Sachs"],
    "dws": ["DWS_Group"], "wisdomtree": ["WisdomTree_Investments", "WisdomTree"], "invesco": ["Invesco"],
    "fidelity": ["Fidelity_Investments"], "ssga": ["State_Street_Global_Advisors"], "capital_group": ["Capital_Group_Companies"],
    "msim": ["Morgan_Stanley_Investment_Management", "Morgan_Stanley"], "pimco": ["PIMCO"], "nuveen": ["Nuveen"],
    "amundi": ["Amundi"], "schroders": ["Schroders"], "allianz_gi": ["Allianz_Global_Investors"], "t_rowe": ["T._Rowe_Price"],
    "franklin": ["Franklin_Templeton", "Franklin_Templeton_Investments"], "federated_hermes": ["Federated_Hermes"],
    "vaneck": ["VanEck"], "global_x": ["Global_X"], "proshares": ["ProShares"],
    "hsbc_uk": ["HSBC_UK", "HSBC"], "barclays": ["Barclays"], "lloyds": ["Lloyds_Banking_Group"], "natwest": ["NatWest_Group"],
    "santander_uk": ["Santander_UK"], "ing": ["ING_Group"], "abn_amro": ["ABN_AMRO"], "rabobank": ["Rabobank"],
    "volksbank": ["De_Volksbank"], "mercer_super": ["Mercer_(consulting_firm)"], "amp": ["AMP_Limited"],
    "cfs": ["Colonial_First_State"], "mlc": ["MLC_Limited"], "vanguard_au": ["The_Vanguard_Group"], "betashares": ["BetaShares"],
    "magellan": ["Magellan_Financial_Group"], "macquarie_am": ["Macquarie_Asset_Management", "Macquarie_Group"],
    "active_super": ["Active_Super"], "ngs_super": ["NGS_Super"], "legalsuper": ["Legalsuper"], "caresuper": ["CareSuper"],
    "future_super": ["Future_Super"], "australian_ethical": ["Australian_Ethical_Investment", "Australian_Ethical"],
    "verve_super": ["Verve_Super"], "hostplus": ["Hostplus"], "diversa": ["Diversa", "Cruelty_Free_Super"],
    "netwealth": ["Netwealth"], "hub24": ["HUB24"], "praemium": ["Praemium"], "morningstar_au": ["Morningstar,_Inc."],
    "russell_au": ["Russell_Investments"], "pendal": ["Pendal_Group"], "perpetual": ["Perpetual_Limited"],
    "northern_trust_au": ["Northern_Trust"], "dimensional": ["Dimensional_Fund_Advisors"], "lazard_am": ["Lazard"],
    "ausbil": ["Ausbil"], "melbourne_securities": ["Melbourne_Securities_Corporation"], "sandhurst": ["Sandhurst_Trustees"],
    "one_investment": ["One_Investment_Group"], "certane": ["Certane"], "hesta": ["HESTA"], "australiansuper": ["AustralianSuper"],
    "aware_super": ["Aware_Super"], "cbus": ["Cbus_Super", "Cbus"], "prime_super": ["Prime_Super"], "twusuper": ["TWUSUPER"],
    "spirit_super": ["Spirit_Super"], "vision_super": ["Vision_Super"], "fiducian": ["Fiducian_Group"],
    "centrepoint": ["Centrepoint_Alliance"], "clime": ["Clime_Investment_Management"], "australian_unity": ["Australian_Unity"],
    "deutsche_bank": ["Deutsche_Bank"], "jpmorgan": ["JPMorgan_Chase"], "nubank": ["Nubank"], "revolut": ["Revolut"],
    "triodos": ["Triodos_Bank"], "amalgamated": ["Amalgamated_Bank"],
}


def main():
    out = []
    for r in ROWS:
        rec = dict(zip(["id", "name", "role", "link", "region", "type", "gdelt_name", "domains"], r))
        rec["case"] = rec["link"] if rec["role"] == P else None
        rec["matched_to"] = rec["link"] if rec["role"] == C else None
        del rec["link"]
        rec["wiki"] = WIKI.get(rec["id"], [rec["name"].replace(" ", "_")])
        out.append(rec)
    ids = [r["id"] for r in out]
    assert len(ids) == len(set(ids))
    with open(CONFIGS / "entities.yaml", "w") as f:
        f.write("# Generated by src/data/make_entities.py (Part B entity panel). DWS is both a positive and a case-study firm.\n")
        yaml.safe_dump(out, f, sort_keys=False, allow_unicode=True, width=200)


if __name__ == "__main__":
    main()
