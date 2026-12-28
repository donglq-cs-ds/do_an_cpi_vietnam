import streamlit as st


def header(title, description):
    with st.container(gap="xxsmall"):
        st.title(title, anchor=False)
        st.markdown(f":gray[{description}]")


def section(label):
    st.subheader(label, anchor=False)


def caption(body):
    st.markdown(f":gray[{body}]")


def metrics(items, widths=None):
    cols = st.columns(widths or len(items), gap="small")
    for col, (label, value, symbol) in zip(cols, items):
        col.metric(label, value, border=True, height="stretch", icon=f":material/{symbol}:")


def tabs(key, sections):
    panels = st.tabs(list(sections), key=key, on_change="rerun")
    for panel, render in zip(panels, sections.values()):
        if panel.open:
            with panel:
                render()


def note(body):
    st.markdown(f":material/lightbulb: :gray[{body}]", width="stretch")


SOURCE = ("Cục Thống kê (NSO) công bố bảng V1101 cho giai đoạn 2006–2025. "
          "Thông cáo hằng tháng bổ sung số liệu từ tháng 1 đến tháng 10/2026.")
