import logging
# Logger
with open('../../app.log', 'w') as _:
    pass
logger = logging.getLogger(__name__)
logging.basicConfig(filename='app.log', level=logging.DEBUG,
                    format='%(asctime)s %(levelname)s %(message)s')