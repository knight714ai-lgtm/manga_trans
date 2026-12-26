import sys
import traceback
from typing import Callable, List, Dict

from . import shared
from .logger import logger as LOGGER

_reported_unhandled = set()


def create_error_dialog(exception: Exception, error_msg: str = None, exception_type: str = None) -> None:
    '''
        Popup a error dialog in main thread
    Args:
        error_msg: Description text prepend before str(exception)
        exception_type: Specify it to avoid errors dialog of the same type popup repeatedly 
    '''

    # Dialogs may be created later or on another thread, outside the original
    # except block, so format the traceback retained by the exception itself.
    detail_traceback = ''.join(traceback.format_exception(
        type(exception), exception, exception.__traceback__,
    ))
    
    if exception_type is None:
        exception_type = ''

    exception_type_empty = exception_type == ''
    show_exception = exception_type_empty or exception_type not in shared.showed_exception

    if show_exception:
        if error_msg is None:
            error_msg = str(exception)
        else:
            error_msg = str(exception) + '\n' + error_msg
        LOGGER.error(error_msg + '\n')
        LOGGER.error(detail_traceback)

        if not shared.HEADLESS:
            shared.create_errdialog_in_mainthread(error_msg, detail_traceback, exception_type)


def report_unhandled_exception(exc_type, exception, exc_traceback) -> None:
    '''
        sys.excepthook for the GUI. PyQt aborts the process when an exception
        leaves a slot unless a hook is installed; unsaved work would be lost.
    '''
    if not issubclass(exc_type, Exception):
        sys.__excepthook__(exc_type, exception, exc_traceback)
        return
    location = exc_traceback
    while location is not None and location.tb_next is not None:
        location = location.tb_next
    source = (exc_type, location and (location.tb_frame.f_code.co_filename, location.tb_lineno))
    if source in _reported_unhandled:
        # Paint and timer slots can repeat the same failure many times a second.
        LOGGER.error(f'Unhandled exception repeated: {exception!r}')
        return
    _reported_unhandled.add(source)
    create_error_dialog(
        exception,
        'An unexpected error interrupted this action, so the page on screen may be '
        'incomplete. Restart the program before editing further.',
        'UnhandledException',
    )


def create_info_dialog(info_msg, btn_type=None, modal: bool = False, frame_less: bool = False, signal_slot_map_list: List[Dict] = None):
    '''
        Popup a info dialog in main thread
    '''
    LOGGER.info(info_msg)
    if not shared.HEADLESS:
        shared.create_infodialog_in_mainthread({'info_msg': info_msg, 'btn_type': btn_type, 'modal': modal, 'frame_less': frame_less, 'signal_slot_map_list': signal_slot_map_list})


def connect_once(signal, exec_func: Callable):
    '''
    signal.emit will only trigger exec_func once
    '''

    def _disconnect_after_called(*func_args, **func_kwargs):

        def _try_disconnect():
            try:
                signal.disconnect(connect_func)
            except:
                print('Failed to disconnect')
                print(traceback.format_exc())

        try:
            exec_func(*func_args, **func_kwargs)
        except Exception as e:
            _try_disconnect()
            raise e
        _try_disconnect()

    connect_func = _disconnect_after_called
    signal.connect(_disconnect_after_called)
