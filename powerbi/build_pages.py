"""Generate Power BI (PBIR) visuals for the Sales and Delivery pages.

Run from the powerbi folder while Power BI Desktop is closed:
    python build_pages.py
It is idempotent: visuals use fixed names and are overwritten on each run.
"""
import json
from pathlib import Path

ROOT = Path(__file__).parent
REPORT = ROOT / "olist_dashboard.Report" / "definition"
MODEL = ROOT / "olist_dashboard.SemanticModel" / "definition" / "tables"
SALES_PAGE = "54fea9fd65467a8b1ce9"
DELIVERY_PAGE = "c5ef8987575b001e4a39"
EXEC_PAGE = "bd15c4ea3fdc1033dfee"
VISUAL_SCHEMA = ("https://developer.microsoft.com/json-schemas/fabric/item/report/"
                 "definition/visualContainer/2.15.0/schema.json")

# ---------------------------------------------------------------- model edits
NEW_MEASURES = {
    "At-Risk Open Orders": (
        "CALCULATE(COUNTROWS(orders), orders[at_risk] = 1, orders[delivered] = 0)",
        "#,0", "Delay Model"),
    "Revenue (K)": ("DIVIDE([Total Revenue], 1000)", "#,0", "Sales"),
}


def add_measures():
    path = MODEL / "_Measures.tmdl"
    text = path.read_text(encoding="utf-8")
    block = ""
    for name, (expr, fmt, folder) in NEW_MEASURES.items():
        if f"measure '{name}'" in text:
            continue
        block += (f"\tmeasure '{name}' = {expr}\n\t\tformatString: {fmt}\n"
                  f"\t\tdisplayFolder: {folder}\n\n")
    if block:
        text = text.replace("\tcolumn Value\n", block + "\tcolumn Value\n", 1)
        path.write_text(text, encoding="utf-8")


def format_installments():
    path = MODEL / "orders.tmdl"
    text = path.read_text(encoding="utf-8")
    head = "\tcolumn payment_installments\n\t\tdataType: double\n"
    if head in text and head + "\t\tformatString: 0\n" not in text:
        text = text.replace(head, head + "\t\tformatString: 0\n", 1)
        path.write_text(text, encoding="utf-8")


def f_max_value(field, max_value, name):
    entity, _ = ref_name(field)
    return {"name": name, "field": field, "type": "Advanced",
            "filter": {"Version": 2, "From": [{"Name": "t", "Entity": entity, "Type": 0}],
                       "Where": [{"Condition": {"Comparison": {
                           "ComparisonKind": 4, "Left": src(field, "t"),
                           "Right": {"Literal": {"Value": f"{max_value}D"}}}}}]}}


def add_seller_code():
    path = MODEL / "orders.tmdl"
    text = path.read_text(encoding="utf-8")
    if "column seller_code" in text:
        return
    col = ("\tcolumn seller_code = LEFT(orders[seller_id], 8)\n"
           "\t\tdataType: string\n\t\tsummarizeBy: none\n\n")
    text = text.replace("\tpartition ", col + "\tpartition ", 1)
    path.write_text(text, encoding="utf-8")


# ------------------------------------------------------------- JSON helpers
def lit(value):
    return {"expr": {"Literal": {"Value": value}}}


def col(entity, prop):
    return {"Column": {"Expression": {"SourceRef": {"Entity": entity}}, "Property": prop}}


def meas(prop):
    return {"Measure": {"Expression": {"SourceRef": {"Entity": "_Measures"}}, "Property": prop}}


def ref_name(field):
    kind = next(iter(field))
    return field[kind]["Expression"]["SourceRef"]["Entity"], field[kind]["Property"]


def projection(field):
    entity, prop = ref_name(field)
    return {"field": field, "queryRef": f"{entity}.{prop}", "nativeQueryRef": prop}


def src(field, alias):
    kind = next(iter(field))
    return {kind: {"Expression": {"SourceRef": {"Source": alias}},
                   "Property": field[kind]["Property"]}}


def gradient(measure_prop, low, high):
    """Conditional background colour scale on a measure (table/matrix values)."""
    rule = {"FillRule": {
        "Input": meas(measure_prop),
        "FillRule": {"linearGradient2": {
            "min": {"color": {"Literal": {"Value": f"'{low}'"}}},
            "max": {"color": {"Literal": {"Value": f"'{high}'"}}},
            "nullColoringStrategy": {"strategy": {"Literal": {"Value": "'asZero'"}}}}}}}
    return {"properties": {"backColor": {"solid": {"color": {"expr": rule}}}},
            "selector": {"data": [{"dataViewWildcard": {"matchingOption": 1}}],
                         "metadata": f"_Measures.{measure_prop}"}}


def f_not_blank(field, name):
    entity, _ = ref_name(field)
    return {"name": name, "field": field, "type": "Categorical",
            "filter": {"Version": 2, "From": [{"Name": "t", "Entity": entity, "Type": 0}],
                       "Where": [{"Condition": {"Not": {"Expression": {"In": {
                           "Expressions": [src(field, "t")],
                           "Values": [[{"Literal": {"Value": "null"}}]]}}}}}]}}


def f_top_n(field, measure_prop, n, name):
    entity, _ = ref_name(field)
    return {"name": name, "field": field, "type": "TopN",
            "filter": {"Version": 2, "From": [
                {"Name": "subquery", "Expression": {"Subquery": {"Query": {
                    "Version": 2,
                    "From": [{"Name": "t", "Entity": entity, "Type": 0},
                             {"Name": "_", "Entity": "_Measures", "Type": 0}],
                    "Select": [{**src(field, "t"), "Name": "field"}],
                    "OrderBy": [{"Direction": 2, "Expression": src(meas(measure_prop), "_")}],
                    "Top": n}}}, "Type": 2},
                {"Name": "t", "Entity": entity, "Type": 0}],
                "Where": [{"Condition": {"In": {
                    "Expressions": [src(field, "t")],
                    "Table": {"SourceRef": {"Source": "subquery"}}}}}]}}


def f_date_range(field, start, end_inclusive, name):
    entity, _ = ref_name(field)

    def cmp(kind, day):
        return {"Comparison": {"ComparisonKind": kind, "Left": src(field, "d"),
                               "Right": {"DateSpan": {"Expression": {"Literal": {
                                   "Value": f"datetime'{day}T00:00:00'"}}, "TimeUnit": 5}}}}
    return {"name": name, "field": field, "type": "Advanced",
            "filter": {"Version": 2, "From": [{"Name": "d", "Entity": entity, "Type": 0}],
                       "Where": [{"Condition": {"And": {"Left": cmp(2, start),
                                                        "Right": cmp(4, end_inclusive)}}}]}}


_z = [100]


def make_visual(page, name, vtype, box, roles=None, title=None, objects=None,
                filters=None, sort_by=None, extra_container=None):
    x, y, w, h = box
    _z[0] += 1
    visual = {"visualType": vtype}
    if roles:
        visual["query"] = {"queryState": {
            role: {"projections": [projection(f) for f in fields]}
            for role, fields in roles.items()}}
        if sort_by is not None:
            visual["query"]["sortDefinition"] = {
                "sort": [{"field": sort_by, "direction": "Descending"}], "isDefaultSort": True}
    if objects:
        visual["objects"] = objects
    container = {}
    if title:
        container["title"] = [{"properties": {"show": lit("true"), "text": lit(f"'{title}'")}}]
        container["subTitle"] = [{"properties": {"show": lit("false")}}]
    if extra_container:
        container.update(extra_container)
    if container:
        visual["visualContainerObjects"] = container
    visual["drillFilterOtherVisuals"] = True
    doc = {"$schema": VISUAL_SCHEMA, "name": name,
           "position": {"x": x, "y": y, "z": _z[0], "height": h, "width": w,
                        "tabOrder": _z[0]},
           "visual": visual}
    if filters:
        doc["filterConfig"] = {"filters": filters}
    out = REPORT / "pages" / page / "visuals" / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "visual.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")


def textbox(page, name, box, text):
    objects = {"general": [{"properties": {"paragraphs": [{"textRuns": [{
        "value": text, "textStyle": {"fontWeight": "bold", "fontSize": "20pt"}}]}]}}]}
    make_visual(page, name, "textbox", box, objects=objects)


def dropdown_slicer(page, name, box, field):
    make_visual(page, name, "slicer", box, roles={"Values": [field]},
                objects={"data": [{"properties": {"mode": lit("'Dropdown'")}}]})


def card(page, name, box, measure_prop, trend=True):
    roles = {"Data": [meas(measure_prop)]}
    if trend:
        roles["TrendVisualCategory"] = [col("dates", "week_start")]
    make_visual(page, name, "cardVisual", box, roles=roles)


# ------------------------------------------------------------ sales page
def build_sales_row3():
    p = SALES_PAGE
    y, h = 660, 405
    make_visual(
        p, "sales_payment_installments", "columnChart", (20, y, 520, h),
        roles={"Category": [col("orders", "payment_installments")],
               "Series": [col("orders", "payment_type_grp")],
               "Y": [meas("Total Orders")]},
        title="Payment Type & Installments Distribution (1-12 installments)",
        objects={"categoryAxis": [{"properties": {"axisType": lit("'Categorical'")}}]},
        filters=[f_max_value(col("orders", "payment_installments"), 12, "f_inst_max"),
                 f_not_blank(col("orders", "payment_installments"), "f_inst_nb")])
    make_visual(
        p, "sales_peak_heatmap", "pivotTable", (550, y, 800, h),
        roles={"Rows": [col("orders", "purchase_weekday")],
               "Columns": [col("orders", "purchase_hour")],
               "Values": [meas("Revenue (K)")]},
        title="Peak Shopping Heatmap - Revenue R$ K (Day of Week vs Hour)",
        objects={
            "subTotals": [{"properties": {"rowSubtotals": lit("false"),
                                          "columnSubtotals": lit("false")}}],
            "values": [{"properties": {"fontSize": lit("8D")}},
                       gradient("Revenue (K)", "#F8FAFC", "#3B82F6")],
            "columnHeaders": [{"properties": {"fontSize": lit("8D")}}]})
    make_visual(
        p, "sales_top_sellers", "tableEx", (1360, y, 540, h),
        roles={"Values": [col("orders", "seller_code"), col("orders", "seller_state"),
                          meas("Total Revenue"), meas("Total Orders"),
                          meas("Avg Review"), meas("Total Freight")]},
        title="Top 15 Sellers Scorecard",
        sort_by=meas("Total Revenue"),
        objects={"values": [gradient("Total Revenue", "#F0FDF4", "#10B981")]},
        filters=[f_top_n(col("orders", "seller_code"), "Total Revenue", 15, "f_top_sellers")])


# ---------------------------------------------------------- delivery page
def build_delivery_page():
    p = DELIVERY_PAGE
    page_json = REPORT / "pages" / p / "page.json"
    page = json.loads(page_json.read_text(encoding="utf-8"))
    page["displayName"] = "Delivery & Delay Risk"
    page_json.write_text(json.dumps(page, indent=2), encoding="utf-8")

    # Header
    textbox(p, "dl_title", (20, 15, 640, 80),
            "Logistics Lead Time & ML Delivery Delay Risk Monitor")
    for i, (prop, name) in enumerate([("order_status", "dl_slicer_status"),
                                      ("same_state", "dl_slicer_same_state"),
                                      ("at_risk", "dl_slicer_at_risk"),
                                      ("seller_state_grp", "dl_slicer_seller_state")]):
        dropdown_slicer(p, name, (680 + i * 305, 15, 295, 80), col("orders", prop))

    # KPI row
    kpis = [("On-Time %", True), ("Late Rate", True), ("Avg Delivery Days", True),
            ("Avg Promised Days", True), ("Avg Delay Days (Late)", True),
            ("At-Risk Open Orders", False), ("Avg Distance (km)", True)]
    for i, (m, trend) in enumerate(kpis):
        card(p, f"dl_card_{i + 1}", (20 + i * 270, 110, 258, 120), m, trend)

    # Row 2
    y2, h2 = 245, 400
    make_visual(
        p, "dl_days_vs_promised", "lineClusteredColumnComboChart", (20, y2, 760, h2),
        roles={"Category": [col("dates", "year_month")],
               "Y": [meas("Avg Delivery Days"), meas("Avg Promised Days")],
               "Y2": [meas("Late Rate")]},
        title="Actual Delivery Days vs Promised Days & Late Rate % by Month",
        filters=[f_date_range(col("dates", "date"), "2017-01-01", "2018-08-31", "f_dl_months")])
    make_visual(
        p, "dl_root_causes", "clusteredBarChart", (790, y2, 540, h2),
        roles={"Category": [col("orders", "main_reason")],
               "Y": [meas("At-Risk Orders")],
               "Tooltips": [meas("Avg Predicted Delay Days")]},
        title="Top Root Causes of Predicted Delays (ML alerts)",
        objects={"labels": [{"properties": {"show": lit("true")}}]},
        sort_by=meas("At-Risk Orders"),
        filters=[f_not_blank(col("orders", "main_reason"), "f_reason_nb")])
    make_visual(
        p, "dl_distance_scatter", "scatterChart", (1340, y2, 560, h2),
        roles={"Category": [col("orders", "route")],
               "Series": [col("orders", "same_state")],
               "X": [meas("Avg Distance (km)")],
               "Y": [meas("Avg Delivery Days")],
               "Size": [meas("Delivered Orders")]},
        title="Shipping Distance vs Delivery Days (Top 40 routes)",
        filters=[f_top_n(col("orders", "route"), "Delivered Orders", 40, "f_top_routes_sc")])

    # Row 3
    y3, h3 = 660, 405
    make_visual(
        p, "dl_review_by_status", "clusteredColumnChart", (20, y3, 520, h3),
        roles={"Category": [col("orders", "delivery_status")],
               "Y": [meas("Avg Review")]},
        title="Customer Review Score by Delivery Status",
        objects={"labels": [{"properties": {"show": lit("true")}}]},
        filters=[f_not_blank(col("orders", "delivery_status"), "f_status_nb")])
    make_visual(
        p, "dl_same_state", "hundredPercentStackedBarChart", (550, y3, 560, h3),
        roles={"Category": [col("orders", "same_state")],
               "Series": [col("orders", "delivery_status")],
               "Y": [meas("Delivered Orders")]},
        title="Intra-State vs Inter-State Delivery Performance",
        filters=[f_not_blank(col("orders", "same_state"), "f_same_nb"),
                 f_not_blank(col("orders", "delivery_status"), "f_status_nb2")])
    make_visual(
        p, "dl_route_matrix", "tableEx", (1120, y3, 780, h3),
        roles={"Values": [col("orders", "route"), meas("Delivered Orders"),
                          meas("Avg Distance (km)"), meas("Avg Delivery Days"),
                          meas("Late Rate"), meas("At-Risk Orders")]},
        title="State-to-State Route & Risk Matrix (Top 20 routes)",
        sort_by=meas("Delivered Orders"),
        objects={"values": [gradient("Late Rate", "#FFFFFF", "#DC2626")]},
        filters=[f_top_n(col("orders", "route"), "Delivered Orders", 20, "f_top_routes")])


def set_page_order():
    path = REPORT / "pages" / "pages.json"
    pages = json.loads(path.read_text(encoding="utf-8"))
    pages["pageOrder"] = [EXEC_PAGE, SALES_PAGE, DELIVERY_PAGE]
    path.write_text(json.dumps(pages, indent=2), encoding="utf-8")


if __name__ == "__main__":
    add_measures()
    add_seller_code()
    format_installments()
    build_sales_row3()
    build_delivery_page()
    set_page_order()
    print("Done.")
