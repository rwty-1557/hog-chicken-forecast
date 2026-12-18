"""Write verified numeric results to four review sheets in the paper's row order."""
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


# ===========================================
# 1. Table membership and published row order
# ===========================================
def table_ids():
    # Table 3 slots 5 and 14 refer to the ARIMA results already used in Tables 4 and 5.
    shared = {5: "T4-01", 14: "T5-01"}
    yield 3, [shared.get(i, f"T3-{i:02}") for i in range(1, 19)]
    for number in (4, 5):
        yield number, [f"T{number}-{i:02}" for i in range(1, 37)]
    # Place each full-input parallel model beside the other parallel variants.
    yield 6, [f"T6-{i:02}" for i in (1, 2, 13, 3, 4, 5, 6, 7, 8, 14, 9, 10, 11, 12)]


# ==============================
# 2. Build the four Excel sheets
# ==============================
def export(metrics, summaries, path):
    """Keep percentage cells numeric and leave the proposed model's IR blank."""
    book = Workbook()
    book.remove(book.active)
    series = {"hog": "Hog futures price", "chicken": "Chicken price"}
    for number, keys in table_ids():
        sheet = book.create_sheet(f"Table {number}")
        sheet.freeze_panes = "D2"
        sheet.sheet_view.showGridLines = False
        second = "Group" if number in (4, 5) else "Series"
        sheet.append(["ID", second, "Model", "RMSE", "MAE", "MAPE (%)", "IR (%)", "DA (%)"])
        for cell in sheet[1]:
            cell.fill = PatternFill("solid", fgColor="183550")
            cell.font = Font(bold=True, color="FFFFFF")
            cell.alignment = Alignment(vertical="center")
        sheet.row_dimensions[1].height = 23
        for col, width in enumerate((12, 23, 64, 14, 14, 15, 15, 15), 1):
            sheet.column_dimensions[get_column_letter(col)].width = width

        # Read names and groups from the catalog and numerical values from the
        # verified summaries, so a fresh run exports its own scores.
        for key in keys:
            meta, values = metrics.loc[key], summaries[key]
            label = meta.inputs if second == "Group" else series[meta.market]
            ir = values["ir_pct"]
            # Divide percentages by 100 once for Excel's percentage number format.
            sheet.append([key, label, meta.model, values["RMSE"], values["MAE"],
                          values["MAPE"] / 100, None if ir is None else ir / 100, values["DA"] / 100])
            index = sheet.max_row
            sheet.row_dimensions[index].height = 32 if len(meta.model) > 55 else 19
            sheet.cell(index, 3).alignment = Alignment(wrap_text=True, vertical="center")
            for cell in sheet[index]:
                if cell.column >= 4:
                    cell.number_format = "0.000000" if cell.column < 6 else "0.0000%"
                if ir is None or index % 2 == 0:
                    cell.fill = PatternFill("solid", fgColor="D3ECE8" if ir is None else "EFF4F8")

        # Close the filter range before appending the sample-specific Naive note.
        sheet.auto_filter.ref = sheet.dimensions
        if number == 3:
            # Keep the explanatory note outside the sortable data range.
            row = sheet.max_row + 2
            sheet.merge_cells(start_row=row, start_column=1, end_row=row, end_column=8)
            note = sheet.cell(row, 1, "Naive predicts no change. Prices changed in all 58 test weeks in each market, so directional accuracy (DA) was 0% for both.")
            note.font = Font(size=10, italic=True, color="354D60")
            note.alignment = Alignment(vertical="center", wrap_text=True)
            sheet.row_dimensions[row].height = 31
    book.save(path)
    print(f"Verified tables -> {path}")
