"""Write verified numeric results to four review sheets in the paper's row order."""
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


# ===========================================
# 1. Table membership and published row order
# ===========================================
def table_ids():
    # Table 3 slots 5 and 14 refer to the ARIMA results already used in Tables 4 and 5.
    for i, keys in enumerate([["T3-10", "T3-11", "T3-12", "T3-13", "T5-01", "T3-15", "T3-16", "T3-17", "T3-18", "T3-01", "T3-02", "T3-03", "T3-04", "T4-01", "T3-06", "T3-07", "T3-08", "T3-09"], ["T5-01", "T5-02", "T5-03", "T5-04", "T5-05", "T5-06", "T5-07", "T5-08", "T5-09", "T5-10", "T5-11", "T5-12", "T5-13", "T5-14", "T5-15", "T5-16", "T5-17", "T5-18", "T5-19", "T5-20", "T5-21", "T5-22", "T5-23", "T5-24", "T5-25", "T5-26", "T5-27", "T5-28", "T5-29", "T5-30", "T5-31", "T5-32", "T5-33", "T5-34", "T5-35", "T5-36"], ["T4-01", "T4-02", "T4-03", "T4-04", "T4-05", "T4-06", "T4-07", "T4-08", "T4-09", "T4-10", "T4-11", "T4-12", "T4-13", "T4-14", "T4-15", "T4-16", "T4-17", "T4-18", "T4-19", "T4-20", "T4-21", "T4-22", "T4-23", "T4-24", "T4-25", "T4-26", "T4-27", "T4-28", "T4-29", "T4-30", "T4-31", "T4-32", "T4-33", "T4-34", "T4-35", "T4-36"], ["T6-07", "T6-08", "T6-14", "T6-09", "T6-10", "T6-11", "T6-12", "T6-01", "T6-02", "T6-13", "T6-03", "T6-04", "T6-05", "T6-06"]], 3):
        yield i, keys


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
