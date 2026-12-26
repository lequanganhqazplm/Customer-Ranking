"""Streamlit-native model selector with rich labels and shared session state."""

import streamlit as st


def render_model_selector(model_names, display_names, type_labels, *, label, key):
    """Render a centered dropdown and return the selected raw model name."""
    if not model_names:
        raise ValueError("A model selector needs at least one model.")

    if key not in st.session_state:
        selected = model_names[0]
        st.session_state[key] = selected
    else:
        selected = st.session_state[key]
    if selected not in model_names:
        selected = model_names[0]
        st.session_state[key] = selected

    def option_label(name):
        name_label = display_names.get(name, name)
        type_label = type_labels.get(name, "")
        return f"{name_label} *({type_label})*" if type_label else name_label

    selector_key = f"{key}_model_selector"
    rev_key = f"{key}_model_popover_rev"
    rev = st.session_state.get(rev_key, 0)
    popover_key = f"{key}_model_popover_{rev}"
    option_key_prefix = f"{key}_model_option_"

    def _select_model(model_name):
        st.session_state[key] = model_name
        st.session_state[rev_key] = rev + 1

    st.markdown(
        f"""
        <style>
          .st-key-{selector_key} [data-testid="stPopoverButton"] {{
            width: 100%; min-height: 48px; justify-content: center;
            text-align: center;
          }}
          .st-key-{selector_key} [data-testid="stPopoverButton"] > div {{
            width: 100%; justify-content: center;
          }}
          .st-key-{selector_key} [data-testid="stPopoverButton"] p {{
            width: 100%; text-align: center; white-space: normal;
          }}
          [class*="st-key-{option_key_prefix}"] button {{
            width: 100%; justify-content: center; text-align: center;
          }}
          [class*="st-key-{option_key_prefix}"] button p {{
            width: 100%; text-align: center; white-space: normal;
          }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.container(key=selector_key):
        st.markdown(
            f'<div style="text-align:center;font-size:1.08rem;font-weight:750;margin-bottom:.35rem">{label}</div>',
            unsafe_allow_html=True,
        )
        with st.popover(
            option_label(selected),
            key=popover_key,
            use_container_width=True,
        ):
            for index, name in enumerate(model_names):
                st.button(
                    option_label(name),
                    key=f"{option_key_prefix}{index}",
                    use_container_width=True,
                    on_click=_select_model,
                    args=(name,),
                )

    return selected
